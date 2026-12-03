"""100% GPU-vectorized Exact 4D Kuhn-Simplex Match Utility LUT.

Mirrors `src/core/utility.rs` (`match_scores_utility_for`, `hand_outcome_utility_with_rules`,
`u01_hand_outcome`) to < 1e-5 across all score vectors, including:
- Exact PlayOK75 pairwise terminal payoffs (`[50, 33.333, 16.667, 0]` untied, exact tie-splits)
- Exact CardGames.io 100 winner-take-all terminal payoffs (unique lowest wins)
- Exact PlayOK optimal Shoot-the-Moon branch selection (`-26` from shooter vs `+26` to opponents)
- Exact 4D Freudenthal/Kuhn simplex 5-vertex interpolation over the 107,520-byte DP tables
- Exact tie-averaging across tied sorted ranks + strictly bounded Korf Max^n tiebreak

Zero Python loops over batch, zero CPU-GPU syncs, `torch.compile`-clean.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

R_AXIS = (0, 1, 2, 4, 6, 9, 12, 16, 20, 26, 33, 42, 52, 65, 80, 100)
G1_AXIS = (0, 1, 2, 4, 6, 9, 12, 16, 21, 27, 35, 45, 60, 80)
D2_AXIS = (0, 1, 3, 6, 10, 15, 22, 32, 45, 70)
D3_AXIS = (0, 2, 5, 10, 18, 28, 42, 70)

NR, NG1, ND2, ND3 = len(R_AXIS), len(G1_AXIS), len(D2_AXIS), len(D3_AXIS)
STRIDE_D3 = 1
STRIDE_D2 = ND3
STRIDE_G1 = ND2 * ND3
STRIDE_R = NG1 * ND2 * ND3
TOTAL_CELLS = NR * STRIDE_R
UTILITY_TABLE_BYTES = TOTAL_CELLS * 6  # 107,520 bytes


def _build_axis_lut(axis: tuple[int, ...], size: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.zeros(size, dtype=np.int64)
    frac = np.zeros(size, dtype=np.float32)
    i = 0
    n = len(axis)
    for v in range(size):
        while i + 1 < n - 1 and axis[i + 1] <= v:
            i += 1
        lo = float(axis[i])
        hi = float(axis[i + 1])
        idx[v] = i
        frac[v] = (float(v) - lo) / (hi - lo) if hi > lo else 0.0
    return idx, frac


def _decode_table_bytes(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if len(raw) != UTILITY_TABLE_BYTES:
        raise ValueError(f"{path}: expected {UTILITY_TABLE_BYTES} bytes, got {len(raw)}")
    arr = np.frombuffer(raw, dtype="<u2").reshape(TOTAL_CELLS, 3).astype(np.int32)
    p0 = arr[:, 0]
    p1 = arr[:, 1]
    p2 = arr[:, 2]
    p3 = np.maximum(0, 65535 - np.minimum(65535, p0 + p1) - p2)
    out = np.stack([p0, p1, p2, p3], axis=1).astype(np.float32) * (1.0 / 65535.0)
    return out  # [17920, 4] float32


class GPUUtilityTable(nn.Module):
    """Exact GPU 4D Kuhn-simplex match utility evaluator (fits in ~280 KB L2 cache)."""

    def __init__(self, core_dir: str | Path | None = None):
        super().__init__()
        if core_dir is None:
            core_dir = Path(__file__).resolve().parent.parent / "src" / "core"
        else:
            core_dir = Path(core_dir)

        wta = _decode_table_bytes(core_dir / "utility_table.bin")
        pw = _decode_table_bytes(core_dir / "utility_table_pairwise.bin")
        self.register_buffer("table_wta", torch.from_numpy(wta))  # [17920, 4]
        self.register_buffer("table_pw", torch.from_numpy(pw))    # [17920, 4]

        for name, axis, sz in (
            ("r", R_AXIS, 101),
            ("g1", G1_AXIS, 81),
            ("d2", D2_AXIS, 71),
            ("d3", D3_AXIS, 71),
        ):
            idx, frac = _build_axis_lut(axis, sz)
            self.register_buffer(f"{name}_idx", torch.from_numpy(idx))
            self.register_buffer(f"{name}_frac", torch.from_numpy(frac))

        self.register_buffer(
            "strides",
            torch.tensor([STRIDE_R, STRIDE_G1, STRIDE_D2, STRIDE_D3], dtype=torch.long),
        )

    @staticmethod
    def pairwise_payoff(scores: torch.Tensor) -> torch.Tensor:
        """Exact PlayOK pairwise terminal payoff: [B, 4] -> [B, 4] float32, sum == 100."""
        # s_i < s_j -> 1.0, s_i == s_j (j != i) -> 0.5
        s_i = scores.unsqueeze(2)  # [B, 4, 1]
        s_j = scores.unsqueeze(1)  # [B, 1, 4]
        lt = (s_i < s_j).float()
        eq = (s_i == s_j).float()
        # Exclude diagonal (i == j) from eq: subtract 1.0 from row sum of eq
        acc = lt.sum(dim=2) + 0.5 * (eq.sum(dim=2) - 1.0)
        return (50.0 / 3.0) * acc

    def match_scores_utility(
        self,
        scores: torch.Tensor,
        target_score: int = 75,
        rules_id: int = 2,
    ) -> torch.Tensor:
        """Exact match utility [B, 4] float32 matching `match_scores_utility_for`.

        rules_id: 1 = CardGamesIo100 (WTA, scale 100), 2 = PlayOk75Pairwise (scale 50).
        scores: [B, 4] integer tensor (int16/int32/int64).
        """
        s_i32 = scores.to(torch.int32)
        s_sorted, ord_idx = torch.sort(s_i32, dim=1, stable=True)  # ascending

        # Unscaled translation-invariant distances
        r = (int(target_score) - s_sorted[:, 3]).clamp(0, 100).long()
        g1 = (s_sorted[:, 1] - s_sorted[:, 0]).clamp(0, 80).long()
        d2 = (s_sorted[:, 2] - s_sorted[:, 1]).clamp(0, 70).long()
        d3 = (s_sorted[:, 3] - s_sorted[:, 2]).clamp(0, 70).long()

        ir = self.r_idx[r]
        tr = self.r_frac[r]
        ig1 = self.g1_idx[g1]
        tg1 = self.g1_frac[g1]
        id2 = self.d2_idx[d2]
        td2 = self.d2_frac[d2]
        id3 = self.d3_idx[d3]
        td3 = self.d3_frac[d3]

        # 4D Kuhn simplex: sort fractional coordinates descending
        f = torch.stack([tr, tg1, td2, td3], dim=1)  # [B, 4]
        f_desc, perm = torch.sort(f, dim=1, descending=True, stable=True)
        st = self.strides[perm]  # [B, 4]

        w0 = (1.0 - f_desc[:, 0]).unsqueeze(1)
        w1 = (f_desc[:, 0] - f_desc[:, 1]).unsqueeze(1)
        w2 = (f_desc[:, 1] - f_desc[:, 2]).unsqueeze(1)
        w3 = (f_desc[:, 2] - f_desc[:, 3]).unsqueeze(1)
        w4 = f_desc[:, 3].unsqueeze(1)

        i0 = ir * STRIDE_R + ig1 * STRIDE_G1 + id2 * STRIDE_D2 + id3 * STRIDE_D3
        i1 = i0 + st[:, 0]
        i2 = i1 + st[:, 1]
        i3 = i2 + st[:, 2]
        i4 = i3 + st[:, 3]

        table = self.table_pw if rules_id == 2 else self.table_wta
        p = w0 * table[i0] + w1 * table[i1] + w2 * table[i2] + w3 * table[i3] + w4 * table[i4]

        # Average probabilities across tied sorted ranks so equal scores get identical values
        # eq_mat[b, i, j] = (s_sorted[b, i] == s_sorted[b, j])
        eq_mat = (s_sorted.unsqueeze(2) == s_sorted.unsqueeze(1)).float()  # [B, 4, 4]
        tie_cnt = eq_mat.sum(dim=2).clamp_min(1.0)  # [B, 4]
        p_avg = torch.bmm(eq_mat, p.unsqueeze(2)).squeeze(2) / tie_cnt

        # Strictly bounded positive tiebreak matching Rust `lookup_utility_with_table`
        diff = (s_sorted - s_sorted[:, 0:1]).float()
        tb = 0.05 / (1.0 + 0.05 * diff)
        live_sorted = 99.80 * p_avg + tb  # [B, 4]

        # Scatter back to original seat order
        live = torch.empty_like(live_sorted)
        live.scatter_(1, ord_idx, live_sorted)

        # Exact terminal overrides
        max_s = s_sorted[:, 3]
        if rules_id == 2:
            if target_score > 0:
                term = max_s >= int(target_score)
                term_payoff = self.pairwise_payoff(s_i32)
                return torch.where(term.unsqueeze(1), term_payoff, live)
            return live
        else:
            # WinnerTakeAll: max >= target AND unique minimum (s_sorted[:, 0] < s_sorted[:, 1])
            term = (max_s >= int(target_score)) & (s_sorted[:, 0] < s_sorted[:, 1])
            wta_payoff = torch.zeros_like(live)
            wta_payoff.scatter_(1, ord_idx[:, 0:1], 100.0)
            return torch.where(term.unsqueeze(1), wta_payoff, live)

    def hand_outcome_utility(
        self,
        match_scores: torch.Tensor,
        raw_hand_points: torch.Tensor,
        target_score: int = 75,
        rules_id: int = 2,
    ) -> torch.Tensor:
        """Exact end-of-hand utility [B, 4] matching `hand_outcome_utility_with_rules`."""
        ms = match_scores.to(torch.int32)
        rp = raw_hand_points.to(torch.int32)

        # Identify moon shooter (exact raw_hand_points == 26)
        is_26 = rp == 26  # [B, 4]
        has_moon = is_26.any(dim=1)  # [B]
        shooter = is_26.long().argmax(dim=1)  # [B] (valid when has_moon)

        # Classic scored points: if moon -> shooter 0, others +26; else raw_hand_points
        moon_plus_delta = torch.where(is_26, torch.zeros_like(rp), torch.full_like(rp, 26))
        normal_next = ms + torch.where(has_moon.unsqueeze(1), moon_plus_delta, rp)
        plus_u = self.match_scores_utility(normal_next, target_score, rules_id)

        if rules_id != 2:
            return plus_u

        # PlayOK75 allows shooter to choose -26 from self instead of +26 to opponents
        minus_delta = torch.where(is_26, torch.full_like(rp, -26), torch.zeros_like(rp))
        minus_next = ms + minus_delta
        minus_u = self.match_scores_utility(minus_next, target_score, rules_id)

        # Shooter picks whichever maximizes shooter's own continuation utility (ties -> +26)
        idx = shooter.unsqueeze(1)
        shooter_plus = plus_u.gather(1, idx).squeeze(1)
        shooter_minus = minus_u.gather(1, idx).squeeze(1)
        pick_minus = has_moon & (shooter_minus > shooter_plus)
        return torch.where(pick_minus.unsqueeze(1), minus_u, plus_u)

    def u01_from_scores(
        self,
        scores: torch.Tensor,
        target_score: int = 75,
        rules_id: int = 2,
    ) -> torch.Tensor:
        scale = 50.0 if rules_id == 2 else 100.0
        return (self.match_scores_utility(scores, target_score, rules_id) / scale).clamp(0.0, 1.0)

    def u01_hand_outcome(
        self,
        match_scores: torch.Tensor,
        raw_hand_points: torch.Tensor,
        target_score: int = 75,
        rules_id: int = 2,
    ) -> torch.Tensor:
        scale = 50.0 if rules_id == 2 else 100.0
        return (self.hand_outcome_utility(match_scores, raw_hand_points, target_score, rules_id) / scale).clamp(0.0, 1.0)
