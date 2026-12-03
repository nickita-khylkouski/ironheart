"""Run from the repo root: ml/.venv/bin/python ml/opt_reviews/v8_transfer_probe.py PATH_TO_RUST_PROBE."""
import argparse
import copy
import json
import math
import subprocess
import sys
import tempfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gpu_train as train
import obs
from gpu_env import outcome_context_gpu
from gpu_models import HEART_P_NP
from gpu_search import value_head_expected_u01_gpu

DEVICE = torch.device("cpu")
UTILITY = train.GPUUtilityTable(Path("src/core"))


@lru_cache(None)
def counts(n):
    x = np.array([(a,b,c,n-a-b-c) for a in range(n+1) for b in range(n+1-a)
                  for c in range(n+1-a-b)], dtype=int)
    coeff = math.factorial(n) / np.prod(np.array([math.factorial(i) for i in range(14)])[x], axis=1)
    prob = coeff[:, None] * np.prod(HEART_P_NP[None, :, :] ** x[:, None, :], axis=2)
    return x, prob


@lru_cache(None)
def payouts(scores, target):
    hearts = counts(13)[0]
    rp = torch.as_tensor(hearts[:, None, :] + 13*np.eye(4, dtype=int)[None, :, :]).reshape(-1,4)
    u = UTILITY.u01_hand_outcome(torch.tensor(scores).expand_as(rp), rp, target, 3).reshape(-1,4,4)
    table = np.zeros((14,14,14,4,4))
    table[tuple(hearts[:, :3].T)] = u.numpy()
    return table


def softmax(x):
    w = np.exp(x - np.max(x))
    return w / w.sum()


def exact_value(logits, ctx, scores, target):
    # Independent exhaustive integration over all residual heart counts; outputs four relative seats.
    h, th, qdone, bundled = (ctx[k] for k in ("h", "table_hearts", "queen_completed", "queen_bundled"))
    table = payouts(tuple(scores), target)
    d, prob = counts(int(13-h.sum()-th))
    cells, component_logits, moons = [], [], {}
    for w in np.flatnonzero(ctx["candidate_w"]):
        b = h.astype(int).copy()
        b[w] += int(th)
        hearts = d + b
        for q in range(4):
            if (qdone >= 0 and q != qdone) or (bundled and q != w):
                continue
            normal = hearts[:,q] != 13
            u = table[(*hearts[:,:3].T, q)]
            if not normal.all():
                moons[q+1] = u[~normal][0]
            if normal.any():
                cells.extend(prob[normal].T @ u[normal] / prob[normal].sum(0)[:, None])
                component_logits.extend(logits[5+9*(4*w+q):5+9*(4*w+q+1)])
    outcomes = dict(moons)
    if cells:
        outcomes[0] = softmax(np.array(component_logits)) @ np.array(cells)
    return softmax(logits[list(outcomes)]) @ np.array(list(outcomes.values()))


def load(name):
    return train.frozen_ihbn(Path(name).read_bytes(), DEVICE)


@torch.no_grad()
def replay(probe, masters):
    torch.set_num_threads(1)
    play = load("models_v7/play_best.ihbn")
    latest = load("models_v7/play_latest.ihbn")
    pass_net = load("models_v7/pass_latest.ihbn")
    nets = {"best": play, "latest": latest}
    float_nets = {}
    for key in nets:
        float_nets[key] = train.PlayNetGPU(arch="v3")
        float_nets[key].load_from_ihbn(f"models_v7/play_{key}.ihbn")
    for name, path in masters.items():
        if path is None:
            continue
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        master = train.PlayNetGPU(arch="v3")
        master.load_state_dict(checkpoint["models"]["play"])
        if master.export_ihbn(3) != Path(f"models_v7/play_{name}.ihbn").read_bytes():
            raise ValueError(f"{path} did not re-export to the named {name} model")
        nets[name+"_master"] = nets[name]
        float_nets[name+"_master"] = master
        if checkpoint["qat_enabled"]:
            nets[name+"_qat"] = nets[name]
            float_nets[name+"_qat"] = copy.deepcopy(master)
            float_nets[name+"_qat"].qat = True
    gen = torch.Generator().manual_seed(120310)
    n = 32
    hands, _, scores = train.deal_hands_gpu(n, DEVICE, rules_id=3, generator=gen)
    dirs = torch.arange(n) % 4
    targets = torch.tensor([75,100,150] * n)[:n]
    masks = (hands.long() * (1 << torch.arange(52))).sum(2)
    lines = torch.cat([masks, dirs[:,None], targets[:,None], scores.long() % 65536], 1).tolist()
    data = subprocess.check_output([str(probe)], input=''.join(
        ' '.join(map(str, line))+'\n' for line in lines), text=True)
    stream = (json.loads(line) for line in data.splitlines())
    passes = torch.zeros(n,4,3,dtype=torch.long)
    measurements = defaultdict(list)
    play_rows, settlements = [], []
    for i in range(n):
        if dirs[i] != 3:
            for seat in range(4):
                indices, rs, chosen, gm_passes = next(stream)
                measurements["pass_changed_gm"].append(int(gm_passes[0] != gm_passes[1]))
                measurements["v7_greedy_pass_vs_gm"].append(int(sorted(chosen) != gm_passes[1]))
                h, sp, cards = train.encode_pass_obs_gpu(hands[i:i+1], seat, dirs[i:i+1], scores[i:i+1], targets[i:i+1], 3)
                assert sorted(h[0].nonzero().flatten().tolist() + sp[0].tolist()) == sorted(indices)
                ps = pass_net(h, sp, cards, dirs[i:i+1])[0]
                measurements["pass_max_abs"].append((ps-torch.tensor(rs)).abs().max().item())
                assert ps.argmax() == torch.tensor(rs).argmax()
                passes[i,seat] = torch.tensor(chosen)
        play_rows.append([next(stream) for _ in range(52)])
        settlements.append(next(stream))
    state = train.apply_passes_gpu(hands, dirs, passes, scores, rules_id=3, target_score=targets)
    for ply in range(52):
        d, sp, t, _ = train.encode_play_obs_gpu(state)
        legal = train.legal_mask_gpu(state)
        pol, val = play(d, sp, t)
        ctx = outcome_context_gpu(state)
        for i, row in enumerate(play_rows):
            seat, broken, idx, rust_pol, rust_val, rust_u, action, search = row[ply]
            assert state.current_actor[i] == seat and bool(state.hearts_broken[i]) == broken
            indices = d[i].nonzero().flatten().tolist() + sp[i][sp[i] != obs.PLAY_BAG_ROWS].tolist()
            assert sorted(indices) == sorted(idx), (i, ply, set(indices)^set(idx))
            measurements["policy_max_abs"].append((pol[i]-torch.tensor(rust_pol)).abs().max().item())
            measurements["value_max_abs"].append((val[i]-torch.tensor(rust_val)).abs().max().item())
            assert pol[i].masked_fill(~legal[i], -torch.inf).argmax() == action
            ctx_i = {k:v[i].numpy() for k,v in ctx.items()}
            exact = exact_value(val[i].double().numpy(), ctx_i, np.roll(scores[i].numpy(), -seat), int(targets[i]))
            measurements["exact_u_max_abs"].append(float(np.max(np.abs(exact-rust_u))))
            if search:
                for j, variant in enumerate(("full","policy","value")):
                    measurements["root_changed_"+variant].append(int(search[j] != search[3+j]))
                measurements["v7_policy_vs_full"].append(int(action != search[3]))
        if ply in (8,24,32,40):
            mc = value_head_expected_u01_gpu(val, ctx, scores, UTILITY, viewer=state.current_actor,
                n_samples=256, target_score=targets, rules_id=3, generator=gen)
            measurements["mc256_u_abs"].extend((mc-torch.tensor([row[ply][5][0] for row in play_rows])).abs().tolist())
        for name, net in nets.items():
            fp, fv = float_nets[name](d, sp, t)
            ip, iv = net(d, sp, t)
            measurements[name+"_policy_abs"].extend((fp-ip).abs().flatten().tolist())
            measurements[name+"_value_abs"].extend((fv-iv).abs().flatten().tolist())
            multi = legal.sum(1)>1
            change = fp.masked_fill(~legal,-torch.inf).argmax(1) != ip.masked_fill(~legal,-torch.inf).argmax(1)
            measurements[name+"_action_change"].extend(change[multi].long().tolist())
        train.step_gpu(state, torch.tensor([row[ply][6] for row in play_rows]))
    assert state.hand_points.tolist() == [s[0] for s in settlements]
    settled = UTILITY.hand_outcome_utility(scores,state.hand_points,targets,3)
    torch.testing.assert_close(settled, torch.tensor([s[1] for s in settlements]), atol=1e-5,rtol=1e-6)
    for k,v in measurements.items():
        print(k, len(v), 'mean', np.mean(v), 'max', np.max(v))
    assert max(measurements["exact_u_max_abs"]) < 1e-5
    for k in ("pass_max_abs","policy_max_abs","value_max_abs"):
        assert max(measurements[k]) < 1e-4


@torch.no_grad()
def live_value_check():
    """Score the same four observed hero decisions per reconstructed complete PlayOK hand."""
    torch.set_num_threads(1)
    records = []
    seen = set()
    for path in sorted(Path("logs/live_v7").glob("**/live_hands.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            tricks = r["completed_tricks"]
            if len(tricks) != 13 or r["jack_minus_10"] or r["pass_dir"] not in ("left","right","across","hold"):
                continue
            key = tuple((tr["leader"], *tr["cards"]) for tr in tricks)
            if key in seen or len({card for tr in tricks for card in tr["cards"]}) != 52:
                continue
            seen.add(key)
            racks = [set() for _ in range(4)]
            for tr in tricks:
                for offset, card in enumerate(tr["cards"]):
                    racks[(tr["leader"]+offset)%4].add(card)
            if set(r["post_pass_hand"]) != racks[0] or any(len(h) != 13 for h in racks):
                continue
            sent, received = set(r["passed_out"]), set(r["received"])
            if r["pass_dir"] != "hold":
                dest = {"left":1, "right":3, "across":2}[r["pass_dir"]]
                if (len(sent) != 3 or len(received) != 3 or
                    not sent <= racks[dest] or not received <= racks[0]):
                    continue
            records.append((r, racks))
    def card_id(c):
        return "CDSH".index(c[-1])*13 + "23456789TJQKA".index(c[0])
    n = len(records)
    hands = torch.zeros(n,4,52,dtype=torch.bool)
    for i, (_, racks) in enumerate(records):
        for seat, rack in enumerate(racks):
            hands[i,seat,[card_id(c) for c in rack]] = True
    targets = torch.tensor([r["target_score"] for r,_ in records])
    scores = torch.tensor([r["start_match_scores"] for r,_ in records])
    dirs = torch.tensor([("left","right","across","hold").index(r["pass_dir"]) for r,_ in records])
    state = train.apply_passes_gpu(hands,dirs,None,scores,rules_id=3,target_score=targets)
    for i,(r,_) in enumerate(records):
        state.out_cards[i,0,[card_id(c) for c in r["passed_out"]]] = True
        state.in_cards[i,0,[card_id(c) for c in r["received"]]] = True
    nets = [load(p) for p in ("models/play.ihbn","models_v7/play_best.ihbn","models_v7/play_latest.ihbn")]
    predictions = np.zeros((n,4,3))
    for ply in range(52):
        trick, off = divmod(ply,4)
        actors = torch.tensor([(r["completed_tricks"][trick]["leader"]+off)%4 for r,_ in records])
        action = torch.tensor([card_id(r["completed_tricks"][trick]["cards"][off]) for r,_ in records])
        assert actors.equal(state.current_actor)
        assert train.legal_mask_gpu(state).gather(1,action[:,None]).all()
        if trick in (2,6,8,10):
            d,s,t,_ = train.encode_play_obs_gpu(state)
            ctx = outcome_context_gpu(state)
            for j, net in enumerate(nets):
                vals = net(d,train.sparse_for_rules_id(s,net.ihbn_rules_id,3),t)[1].double().numpy()
                for i in (actors==0).nonzero().flatten().tolist():
                    row_ctx = {k:v[i].numpy() for k,v in ctx.items()}
                    predictions[i,(2,6,8,10).index(trick),j] = exact_value(
                        vals[i], row_ctx, scores[i].tolist(), int(targets[i]))[0]
        train.step_gpu(state,action)
    truth = UTILITY.u01_hand_outcome(scores,state.hand_points,targets,3)[:,0].numpy()
    mse = ((predictions-truth[:,None,None])**2).mean(1)
    for objective in sorted({r["objective"] for r,_ in records}):
        subset = mse[[r["objective"] == objective for r,_ in records]]
        diffs = subset-subset[:,:1]
        print(objective,len(subset),"MSE",subset.mean(0),"paired hand SE",diffs.std(0,ddof=1)/len(subset)**.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("probe", nargs="?")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--rlib", type=Path)
    parser.add_argument("--master-best", type=Path)
    parser.add_argument("--master-latest", type=Path)
    args = parser.parse_args()
    masters = {"best": args.master_best, "latest": args.master_latest}
    if args.live:
        live_value_check()
    elif args.rlib:
        # Link only this small driver; Cargo and the shared target directory stay idle.
        rlib = args.rlib
        paths = [arg for dep in Path("target/release/build").glob("*/*/out")
                 for arg in ("-L", f"dependency={dep}")]
        with tempfile.TemporaryDirectory(dir="ml/checkpoints") as scratch:
            probe = Path(scratch) / "probe"
            subprocess.run(["rustc","--edition=2024","-O",str(Path(__file__).with_suffix(".rs")),
                            "--extern",f"ironheart={rlib}",*paths,"-o",str(probe)], check=True)
            replay(probe, masters)
    elif args.probe:
        replay(args.probe, masters)
    else:
        parser.error("supply a Rust probe, --rlib, or --live")
