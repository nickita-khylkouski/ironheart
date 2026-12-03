"""V7 component-isolated, duplicate WTA matches against fixed opponents."""
import math

import torch

from gpu_env import (
    apply_passes_gpu,
    deal_hands_gpu,
    encode_play_obs_gpu,
    legal_mask_gpu,
    sparse_for_rules_id,
    step_gpu,
)
from gpu_search import GumbelSearchConfig, gumbel_root_search_gpu, index_state


def paired_result(candidate_wins, control_wins):
    better = int((candidate_wins & ~control_wins).sum())
    worse = int((control_wins & ~candidate_wins).sum())
    discordant = better + worse
    # One-sided exact McNemar/sign test, conditioned on discordant duplicate matches.
    p = sum(math.comb(discordant, k) for k in range(better, discordant + 1)) / (1 << discordant)
    return dict(pairs=candidate_wins.numel(), better=better, worse=worse, p=p,
                delta_win_rate=(better - worse) / candidate_wins.numel(),
                passed=better > worse and p < 0.025)


@torch.no_grad()
def duplicate_winners(head, candidate, anchor, incumbent, utility, choose_passes, *,
                      games, seed, device, primary=75, mixed=True):
    """Focal seat 0 changes only the named component. Its three opponents stay frozen.

    Each arm gets identical shuffled hands, cyclic passes, targets and search seeds.
    Belief gates exercise PIMC on focal decisions in tricks 9 and 11. Other gates
    use greedy deployment logits. Finished rows keep their terminal scores.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    arms = [anchor[head], candidate] + ([incumbent] if incumbent is not None else [])
    n = len(arms)
    base_scores = torch.zeros(games, 4, device=device, dtype=torch.int32)
    scores = base_scores.repeat(n, 1)
    row = torch.arange(games, device=device)
    target = torch.full_like(row, primary)
    if mixed:
        quantile = (row + 0.5) / games
        target = torch.where(quantile < .64, 75, torch.where(quantile < .93, 100, 150))
    targets = target.repeat(n)
    done = torch.zeros(games*n, device=device, dtype=torch.bool)
    search = GumbelSearchConfig(m=4, worlds=4, determinize="belief", horizon=0,
                                rollout_temp=0, root_value=False, rules_id=3)
    anchor_pass_rid = getattr(anchor["pass"], "ihbn_rules_id", 3)
    anchor_play_rid = getattr(anchor["play"], "ihbn_rules_id", 3)
    hand = 0
    while not bool(done.all()):
        dirs = torch.full_like(row, hand % 4)
        cards, _, _ = deal_hands_gpu(games, device, pass_dir=dirs, match_scores=base_scores, generator=gen)
        cards = cards.repeat(n, 1, 1)
        dirs = dirs.repeat(n)
        if hand % 4 == 3:
            passes = None
        else:
            passes = choose_passes(anchor["pass"], cards, dirs, scores, targets, anchor_pass_rid, explore_eps=0)
            if head == "pass":
                for arm, net in enumerate(arms[1:], 1):
                    sl = slice(arm*games, (arm+1)*games)
                    net_rid = getattr(net, "ihbn_rules_id", 3)
                    passes[sl, 0] = choose_passes(net, cards[sl], dirs[sl], scores[sl], target,
                                                  net_rid, explore_eps=0, seats=(0,))[:, 0]
        state = apply_passes_gpu(cards, dirs, passes, scores, rules_id=3, target_score=targets)
        for ply in range(52):
            legal = legal_mask_gpu(state)
            if ply == 0 or ply >= 48:
                action = legal.long().argmax(1)
            else:
                dense, sparse, tac, _ = encode_play_obs_gpu(state, legal_mask=legal)
                sparse_anchor = sparse_for_rules_id(sparse, anchor_play_rid, 3)
                logits = anchor["play"](dense, sparse_anchor, tac, policy_only=True)[0]
                action = logits.masked_fill(~legal, -1e9).argmax(1)
                if head == "play":
                    for arm, net in enumerate(arms[1:], 1):
                        sl = slice(arm*games, (arm+1)*games)
                        sp_arm = sparse_for_rules_id(sparse[sl], getattr(net, "ihbn_rules_id", 3), 3)
                        pol = net(dense[sl], sp_arm, tac[sl], policy_only=True)[0]
                        focal = pol.masked_fill(~legal[sl], -1e9).argmax(1)
                        action[sl] = torch.where(state.current_actor[sl] == 0, focal, action[sl])
                elif head == "belief" and ply // 4 in (8, 10):
                    for arm, net in enumerate(arms):
                        group = row + arm*games
                        idx = group[(state.current_actor[group] == 0) & (legal[group].sum(1) > 1) & ~done[group]]
                        if idx.numel():
                            rng = torch.Generator(device=device).manual_seed(seed + 52*hand + ply)
                            result = gumbel_root_search_gpu(index_state(state, idx), anchor["play"],
                                utility, search, belief_net=net, generator=rng,
                                prior=(legal[idx], logits[idx], None))
                            action[idx] = result.pi_improved.argmax(1)
            step_gpu(state, action)
        after = utility.next_match_scores(scores, state.hand_points, targets, 3)
        scores = torch.where(done[:, None], scores, after)
        lowest = scores.amin(1, keepdim=True)
        done |= (scores.amax(1) >= targets) & ((scores == lowest).sum(1) == 1)
        hand += 1
    return (scores.argmin(1) == 0).reshape(n, games)
