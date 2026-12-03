"""Seeded local component benchmark. Run from IronHeart with ml/.venv/bin/python."""
import argparse
import hashlib
import json
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gpu_train as t


def policy_scaling(device):
    """Time one cached block of eight learner decisions at each batch size."""
    net = t.PlayNetGPU(arch="v3").to(device)
    net.qat = True
    cache = getattr(t, "cached_play_qat", lambda *args: nullcontext())
    for batch in (1024, 8192, 16384):
        x = (torch.randint(2, (batch, 208), device=device).float(),
             torch.randint(net.bag.num_embeddings, (batch, 106), device=device),
             torch.rand(batch, 52, 24, device=device))
        times = []
        for _ in range(4):
            if device.type == "mps":
                torch.mps.synchronize()
            elif device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            with torch.no_grad(), cache(net):
                for _ in range(8):
                    t._learner_policy(net, *x)
            if device.type == "mps":
                torch.mps.synchronize()
            elif device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - start) / 8)
        print(batch, round(statistics.median(times[1:]) * 1000, 3), "ms/forward", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--scaling", action="store_true", help="Only benchmark production-sized policy batches")
    p.add_argument("--profile", action="store_true", help="Count CPU operators in eight QAT forwards")
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    dev = torch.device(args.device)
    torch.manual_seed(314159)
    torch.set_num_threads(2)
    if args.scaling:
        return policy_scaling(dev)
    cfg = t.TrainConfig(batch_games=32, minibatch_size=416, ppo_epochs=1, league_self_frac=.55,
        league_champ_frac=.10, league_hist_frac=.15, league_human_frac=.12, value_event_coef=.75,
        pass_worlds=2, pass_candidates=4, pass_deals=8, pass_shrinkage=True,
        p_search=.15, search_worlds=2, search_m=4)
    play, hist = [t.PlayNetGPU(arch="v3").to(dev) for _ in range(2)]
    belief, oracle, passes = t.BeliefNetGPU().to(dev), t.OracleCriticGPU().to(dev), t.PassNetGPU().to(dev)
    for m in (play, hist, belief, passes):
        m.qat = True
    frozen = t.frozen_ihbn(play.export_ihbn(3), dev)
    utility = t.GPUUtilityTable().to(dev)
    value = t.ValueLossGPU().to(dev)
    opts = [t._make_adamw(m.parameters(), 1e-4, 1e-4, dev) for m in (play, oracle, belief, passes)]
    cache = getattr(t, "cached_play_qat", lambda *args: nullcontext())
    def rollout(search):
        with torch.no_grad(), cache(play, hist):
            return t.collect_selfplay_rollout(play, frozen, hist, oracle, passes, utility, cfg, dev,
                                              run_search=search, belief_eager=belief, champ_pass=passes)

    def sync():
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize(dev)
    def bench(name, fn):
        times = []
        for i in range(args.repeats + 1):
            sync()
            start = time.perf_counter()
            result = fn()
            sync()
            times.append(time.perf_counter() - start)
        print(name, round(statistics.median(times[1:]) * 1000, 2), "ms", flush=True)
        return result

    buf = bench("rollout", lambda: rollout(False))
    ex = bench("rollout+search", lambda: rollout(True))
    for key in ("action", "dense", "sparse", "logp_old", "adv", "pi_search", "has_search"):
        print(key, hashlib.sha256(ex[key].cpu().numpy().tobytes()).hexdigest()[:16])
    upd = bench("update", lambda: t.train_play_and_belief_step(play, oracle, belief, value, *opts[:3], ex, cfg, dev))
    loss = bench("pass", lambda: t.train_pass_dmc_step(passes, play, utility, opts[3], cfg, dev))
    dp = bench("exact eval", lambda: t.evaluate_belief_exact_dp(belief, buf, 32))
    ev = bench("paired eval", lambda: t.evaluate_gpu_arena(play, passes, frozen, passes, utility, 32, 75, 3, dev))
    frozen_pass = t.frozen_ihbn(passes.export_ihbn(3), dev)
    positions = t.fixed_value_positions({"play": frozen, "pass": frozen_pass}, utility, 32, 75, dev, 314)
    brier = bench("fixed Brier", lambda: t.fixed_value_brier(frozen, positions, utility, 75, 315))
    wins = torch.randint(2, (2, 512), device=dev)
    paired = bench("sign test", lambda: t.paired_result(*wins))
    print("fixed Brier", brier, "paired p", paired["p"])
    if args.profile:
        data = ex["dense"][:32].float(), ex["sparse"][:32].long(), torch.ones(32, 52, 24, device=dev)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            with torch.no_grad(), cache(play):
                for _ in range(8):
                    t._learner_policy(play, *data)
        ops = {event.key: event.count for event in prof.key_averages()}
        print("aten operator calls", sum(n for key, n in ops.items() if key.startswith("aten::")),
              "amax", ops.get("aten::amax", 0), "round", ops.get("aten::round", 0))
    print(json.dumps(dict(update=upd, pass_loss=loss, dp=dp, eval=ev), sort_keys=True))


if __name__ == "__main__":
    main()
