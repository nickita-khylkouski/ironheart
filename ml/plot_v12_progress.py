#!/usr/bin/env python3
"""Render the IronHeart v12 Grand Finale Progress & Telemetry Dashboard PNG.

Reads live PlayOK JSONL logs (`ml/data/live_hands.jsonl`,
`ml/data/playok_spectated_hands.jsonl`), Boat gate JSONs (`logs/boat_gate_*.json`,
`/tmp/*gate*/summary.json`, `/tmp/*boat*gate*.json`), and an optional
`--extra-gates-json` override to produce a publication-grade 4-panel dark-slate
PNG dashboard (`ml/opt_reviews/v12_progress_dashboard.png`).

`--extra-gates-json` supports either:
  1. Stage-keyed dict:
     {
       "v11": {"gm4": {"delta_elo": 25.8, "ci95": [-21.2, 72.7]}, "human_zoo": {...}},
       "v12_pass_v4": {"gm4": "/path/to/summary.json", "human_zoo": {...}},
       "v12_dropin": {"gm4": {...}, "human_zoo": {...}},
       "v12_full": {"gm4": {...}, "human_zoo": {...}}
     }
  2. Flat list of entries:
     [{"stage": "v12_full", "suite": "gm4", "delta_elo": 46.12, "ci95": [14.47, 78.43]}]
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Dark-Slate Publication Palette
# ---------------------------------------------------------------------------
BG_FIG = "#0d1117"
BG_AX = "#161b22"
BG_BADGE = "#1d2531"
BORDER = "#2d3748"
GRID = "#263040"
TXT_PRIMARY = "#f0f6fc"
TXT_SECONDARY = "#9fb0c4"
TXT_MUTED = "#6e7f96"

CYAN = "#38bdf8"
EMERALD = "#34d399"
AMBER = "#fbbf24"
VIOLET = "#a78bfa"
ROSE = "#fb7185"
SLATE_BAR = "#64748b"

STAGE_SPECS = [
    ("v10", "v10\nBaseline"),
    ("v11", "v11\nAlpha-μ+bmix"),
    ("v12_pass_v4", "v12 PassV4\n(8-desc solo)"),
    ("v12_dropin", "v12 Full\nDrop-In"),
    ("v12_full", "v12 Full\n+ RootTF"),
]

# Verified Grand Finale 256-family Boat gate results (1,024 matches/arm each),
# anchored at v10 = 0.0 Elo. Overridable via discovered JSONs or --extra-gates-json.
VERIFIED_FINAL_GATES: dict[str, dict[str, dict[str, Any]]] = {
    "v10": {
        "gm4": {"delta_elo": 0.0, "ci95": [0.0, 0.0], "note": "Anchor"},
        "human_zoo": {"delta_elo": 0.0, "ci95": [0.0, 0.0], "note": "Anchor"},
    },
    "v11": {
        "gm4": {"delta_elo": 25.78, "ci95": [-21.23, 72.72], "families": 128, "pool": "Final"},
    },
    "v12_pass_v4": {
        "gm4": {"delta_elo": 33.06, "ci95": [1.35, 64.42], "families": 256, "pool": "Final"},
        "human_zoo": {"delta_elo": 37.57, "ci95": [9.76, 66.10], "families": 256, "pool": "Final"},
    },
    "v12_dropin": {
        "gm4": {"delta_elo": 27.14, "ci95": [-7.53, 62.37], "families": 256, "pool": "Final"},
        "human_zoo": {"delta_elo": 26.49, "ci95": [-3.08, 56.75], "families": 256, "pool": "Final"},
    },
    "v12_full": {
        "gm4": {
            "delta_elo": 46.12,
            "ci95": [14.47, 78.43],
            "families": 256,
            "pool": "Final",
            "win_pct": 29.51,
            "ctrl_win_pct": 24.30,
            "d_conc_moons": -1.55,
            "d_own_moons": +1.85,
            "deep_dd_ms": -67.34,
        },
        "human_zoo": {
            "delta_elo": 27.70,
            "ci95": [0.12, 55.48],
            "families": 256,
            "pool": "Final",
            "table_elo": 258.8,
            "d_conc_moons": -0.59,
            "d_own_moons": +1.59,
            "deep_dd_ms": -58.12,
        },
    },
}


# ---------------------------------------------------------------------------
# Data Loaders
# ---------------------------------------------------------------------------
def _safe_load_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _parse_boat_gate_dict(obj: dict[str, Any]) -> dict[str, Any] | None:
    """Extract {delta_elo, ci95: [lo, hi], families, pool} from a Boat gate JSON."""
    if not isinstance(obj, dict):
        return None
    if "paired" in obj and isinstance(obj["paired"], dict):
        paired = obj["paired"]
        if "delta_elo" in paired:
            d_elo = float(paired["delta_elo"])
            ci = paired.get("delta_elo_ci95")
            if isinstance(ci, list) and len(ci) == 2:
                ci_pair = [float(ci[0]), float(ci[1])]
            else:
                ci_pair = [d_elo, d_elo]
            return {
                "delta_elo": d_elo,
                "ci95": ci_pair,
                "families": obj.get("families"),
                "pool": obj.get("pool"),
                "tier": obj.get("tier"),
            }
    if "delta_elo" in obj:
        d_elo = float(obj["delta_elo"])
        ci = obj.get("ci95") or obj.get("delta_elo_ci95")
        if isinstance(ci, list) and len(ci) == 2:
            ci_pair = [float(ci[0]), float(ci[1])]
        elif "ci95_low" in obj and "ci95_high" in obj:
            ci_pair = [float(obj["ci95_low"]), float(obj["ci95_high"])]
        elif "se" in obj:
            half = 1.96 * float(obj["se"])
            ci_pair = [d_elo - half, d_elo + half]
        else:
            ci_pair = [d_elo, d_elo]
        return {
            "delta_elo": d_elo,
            "ci95": ci_pair,
            "families": obj.get("families"),
            "pool": obj.get("pool"),
            "tier": obj.get("tier"),
        }
    return None


def _classify_gate_path(path_str: str, obj: dict[str, Any]) -> tuple[str | None, str | None]:
    """Infer (stage, suite) from a discovered Boat gate JSON path & payload."""
    low = path_str.lower()
    if "hp_v3" in low or "wild_v4" in low or "v7_" in low or "v8_" in low or "v9_" in low:
        return None, None
    stage: str | None = None
    if "v12" in low and ("pass" in low or "passv4" in low or "pass_v4" in low) and "dd20" not in low:
        stage = "v12_pass_v4"
    elif "v12" in low and "dropin" in low:
        stage = "v12_dropin"
    elif "v12" in low and ("roottf" in low or "root_tf" in low or "full" in low):
        stage = "v12_full"
    elif "v11" in low and "final" in low:
        stage = "v11"
    elif "v10" in low and "final" in low:
        stage = "v10"
    if stage is None:
        return None, None

    tier = str(obj.get("tier") or obj.get("suite") or "").lower()
    if "zoo" in low or "human" in low or "zoo" in tier or "human" in tier:
        suite = "human_zoo"
    else:
        suite = "gm4"
    return stage, suite


def load_boat_gates(
    gate_globs: list[str],
    extra_gates_path: str | None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Return nested map: gates[stage][suite] = {delta_elo, ci95, ...}."""
    gates: dict[str, dict[str, dict[str, Any]]] = {
        st: {su: dict(val) for su, val in smap.items()} for st, smap in VERIFIED_FINAL_GATES.items()
    }

    seen_paths: set[str] = set()
    for pat in gate_globs:
        for match in sorted(glob.glob(pat)):
            if match in seen_paths:
                continue
            seen_paths.add(match)
            p = Path(match)
            if not p.is_file():
                continue
            obj = _safe_load_json(p)
            if not isinstance(obj, dict):
                continue
            parsed = _parse_boat_gate_dict(obj)
            if parsed is None:
                continue
            stage, suite = _classify_gate_path(match, obj)
            if stage and suite:
                existing = gates[stage].get(suite)
                if existing is None or str(parsed.get("pool", "")).lower() == "final":
                    merged = dict(existing or {})
                    merged.update(parsed)
                    merged["source"] = str(p)
                    gates[stage][suite] = merged

    if extra_gates_path:
        ep = Path(extra_gates_path)
        raw = _safe_load_json(ep)
        if isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict):
                    continue
                st = str(item.get("stage", "")).strip().lower()
                su = str(item.get("suite", "")).strip().lower()
                if su in ("4xgm", "4×gm", "gm", "gm4"):
                    su = "gm4"
                elif su in ("zoo", "human-zoo", "human_zoo"):
                    su = "human_zoo"
                parsed = _parse_boat_gate_dict(item)
                if st in gates and su in ("gm4", "human_zoo") and parsed is not None:
                    gates[st][su] = parsed
        elif isinstance(raw, dict):
            for st_key, suite_map in raw.items():
                st = str(st_key).strip().lower()
                if st not in gates or not isinstance(suite_map, dict):
                    continue
                for su_key, val in suite_map.items():
                    su = str(su_key).strip().lower()
                    if su in ("4xgm", "4×gm", "gm", "gm4"):
                        su = "gm4"
                    elif su in ("zoo", "human-zoo", "human_zoo"):
                        su = "human_zoo"
                    else:
                        continue
                    if isinstance(val, str):
                        sub_obj = _safe_load_json(Path(val))
                        parsed = _parse_boat_gate_dict(sub_obj) if isinstance(sub_obj, dict) else None
                    elif isinstance(val, dict):
                        parsed = _parse_boat_gate_dict(val)
                    else:
                        parsed = None
                    if parsed is not None:
                        gates[st][su] = parsed

    return gates


def load_live_elo_series(live_hands_path: Path) -> dict[str, Any]:
    """Parse completed/rated matches & Mac Mini v11 deploy marker from live_hands.jsonl."""
    rows: list[dict[str, Any]] = []
    if live_hands_path.exists():
        for line in live_hands_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue

    if not rows:
        return {
            "n_hands": 0,
            "match_x": [],
            "match_elo": [],
            "match_is_mac": [],
            "match_place": [],
            "match_is_full": [],
            "mac_deploy_x": None,
            "mac_deploy_elo": None,
            "n_full_matches": 0,
            "n_total_events": 0,
            "n_first_all": 0,
            "n_top2_all": 0,
            "n_mac_full": 0,
            "n_mac_first": 0,
            "peak_all": None,
            "peak_mac": None,
            "latest_elo": None,
        }

    mac_first_hand: int | None = None
    for idx, h in enumerate(rows):
        for dec in h.get("decisions") or []:
            eb = str(dec.get("engine_build") or "")
            if eb.startswith("native-crc32-"):
                mac_first_hand = idx
                break
        if mac_first_hand is not None:
            break

    start_elo = int(rows[0].get("my_rating") or 1200)
    match_x: list[int] = [0]
    match_elo: list[int] = [start_elo]
    match_is_mac: list[bool] = [False]
    match_place: list[int | None] = [None]
    match_is_full: list[bool] = [False]

    mac_deploy_x: float | None = None
    mac_deploy_elo: int | None = None

    m_num = 0
    for i, h in enumerate(rows):
        scores = h.get("end_match_scores") or []
        tgt = int(h.get("target_score") or 100)
        go = h.get("game_outcome")
        is_full = len(scores) == 4 and max(scores) >= tgt
        is_aband = go == -3

        if mac_first_hand is not None and mac_deploy_x is None and i >= mac_first_hand:
            mac_deploy_x = float(m_num) + 0.5
            mac_deploy_elo = int(h.get("my_rating") or match_elo[-1])

        if not (is_full or is_aband):
            continue

        m_num += 1
        place: int | None = None
        if len(scores) == 4:
            my_sc = scores[0]
            place = 1 + sum(1 for s in scores if s < my_sc)

        post_r = rows[i + 1].get("my_rating") if (i + 1 < len(rows)) else None
        if post_r is None:
            post_r = h.get("end_rating") or h.get("my_rating") or match_elo[-1]

        is_mac = mac_first_hand is not None and i >= mac_first_hand
        match_x.append(m_num)
        match_elo.append(int(post_r))
        match_is_mac.append(is_mac)
        match_place.append(place)
        match_is_full.append(is_full)

    n_full_all = sum(1 for f in match_is_full if f)
    n_first_all = sum(1 for f, p in zip(match_is_full, match_place) if f and p == 1)
    n_top2_all = sum(1 for f, p in zip(match_is_full, match_place) if f and p is not None and p <= 2)
    n_mac_full = sum(1 for f, m in zip(match_is_full, match_is_mac) if f and m)
    n_mac_first = sum(1 for f, m, p in zip(match_is_full, match_is_mac, match_place) if f and m and p == 1)

    mac_elos = [e for e, m in zip(match_elo, match_is_mac) if m]
    if mac_deploy_elo is not None:
        mac_elos = [mac_deploy_elo] + mac_elos

    return {
        "n_hands": len(rows),
        "match_x": match_x,
        "match_elo": match_elo,
        "match_is_mac": match_is_mac,
        "match_place": match_place,
        "match_is_full": match_is_full,
        "mac_deploy_x": mac_deploy_x,
        "mac_deploy_elo": mac_deploy_elo,
        "n_full_matches": n_full_all,
        "n_total_events": m_num,
        "n_first_all": n_first_all,
        "n_top2_all": n_top2_all,
        "n_mac_full": n_mac_full,
        "n_mac_first": n_mac_first,
        "peak_all": max(match_elo),
        "peak_mac": max(mac_elos) if mac_elos else None,
        "latest_elo": match_elo[-1],
    }


def load_spectator_elos(spec_path: Path) -> dict[str, Any]:
    """Load all seat ratings from playok_spectated_hands.jsonl."""
    seat_elos: list[int] = []
    n_hands = 0
    if spec_path.exists():
        for line in spec_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                h = json.loads(line)
            except Exception:
                continue
            n_hands += 1
            for pl in h.get("players") or []:
                r = pl.get("rating")
                if isinstance(r, (int, float)) and r > 0:
                    seat_elos.append(int(r))
    arr = np.array(seat_elos, dtype=np.int32)
    return {
        "n_hands": n_hands,
        "elos": arr,
        "n_seats": int(arr.size),
        "mean": float(arr.mean()) if arr.size else 0.0,
        "max": int(arr.max()) if arr.size else 0,
        "min": int(arr.min()) if arr.size else 0,
        "ge_1700": int((arr >= 1700).sum()) if arr.size else 0,
        "ge_1800": int((arr >= 1800).sum()) if arr.size else 0,
        "ge_2000": int((arr >= 2000).sum()) if arr.size else 0,
    }


# ---------------------------------------------------------------------------
# Panel Renderers
# ---------------------------------------------------------------------------
def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_AX)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(0.9)
    ax.tick_params(colors=TXT_SECONDARY, labelsize=8.4, length=3.5, width=0.8)
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.65, alpha=0.85)
    ax.set_axisbelow(True)


def _panel_header(ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", color=TXT_PRIMARY, fontsize=11.4, fontweight="bold", pad=10)
    ax.text(
        1.0,
        1.032,
        subtitle,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color=TXT_MUTED,
        fontsize=8.1,
    )


def plot_panel1_elo_progression(ax: plt.Axes, gates: dict[str, dict[str, dict[str, Any]]]) -> None:
    _style_axis(ax)
    _panel_header(
        ax,
        "1. Engine Elo Progression (Boat Gates)",
        "256-family (1,024 matches/arm) · 95% CI",
    )

    x = np.arange(len(STAGE_SPECS), dtype=float)
    bar_w = 0.35
    suites = [
        ("gm4", "4×GM Boat Gate", CYAN, -bar_w / 2),
        ("human_zoo", "Human-Zoo Boat Gate", EMERALD, +bar_w / 2),
    ]

    y_vals: list[float] = [0.0, -28.0, 82.0]
    for st_key, _ in STAGE_SPECS:
        for su_key, _, _, _ in suites:
            entry = gates.get(st_key, {}).get(su_key)
            if entry is not None:
                y_vals.append(float(entry["delta_elo"]))
                y_vals.append(float(entry["ci95"][0]))
                y_vals.append(float(entry["ci95"][1]))
    y_min = min(y_vals) - 24.0
    y_max = max(y_vals) + 28.0

    ax.axhline(0.0, color=TXT_MUTED, linewidth=1.0, linestyle="-", alpha=0.75, zorder=2)

    # Subtle highlight backdrop behind the Flagship v12 Full + RootTF stage
    flag_x = x[-1]
    ax.axvspan(flag_x - 0.44, flag_x + 0.44, color=VIOLET, alpha=0.075, zorder=1)

    for su_key, su_label, color, offset in suites:
        first_legend = True
        for i, (st_key, _) in enumerate(STAGE_SPECS):
            entry = gates.get(st_key, {}).get(su_key)
            cx = x[i] + offset
            if entry is None:
                # Single-suite missing (v11 Human-Zoo was not run)
                ax.text(
                    cx,
                    4.0,
                    "n/a",
                    ha="center",
                    va="bottom",
                    color=TXT_MUTED,
                    fontsize=7.3,
                    fontstyle="italic",
                )
                continue

            val = float(entry["delta_elo"])
            ci_lo, ci_hi = float(entry["ci95"][0]), float(entry["ci95"][1])
            err_lo = max(0.0, val - ci_lo)
            err_hi = max(0.0, ci_hi - val)
            sig_pos = (st_key != "v10") and (ci_lo > 0.0)

            lbl = su_label if first_legend else None
            first_legend = False

            if st_key == "v10":
                ax.bar(
                    cx,
                    2.5,
                    width=bar_w * 0.86,
                    bottom=-1.25,
                    color=color,
                    alpha=0.45,
                    edgecolor=color,
                    linewidth=1.1,
                    label=lbl,
                    zorder=3,
                )
                if su_key == "gm4":
                    ax.text(
                        x[i],
                        6.5,
                        "0.0 Elo\n(Anchor)",
                        ha="center",
                        va="bottom",
                        color=TXT_SECONDARY,
                        fontsize=7.6,
                        fontweight="bold",
                    )
            else:
                edge_col = AMBER if sig_pos else "#ffffff24"
                edge_lw = 1.25 if sig_pos else 0.8
                ax.bar(
                    cx,
                    val,
                    width=bar_w * 0.86,
                    color=color,
                    alpha=0.88 if sig_pos else 0.72,
                    edgecolor=edge_col,
                    linewidth=edge_lw,
                    label=lbl,
                    zorder=3,
                )
                if err_lo > 0.0 or err_hi > 0.0:
                    ax.errorbar(
                        cx,
                        val,
                        yerr=[[err_lo], [err_hi]],
                        fmt="none",
                        ecolor=TXT_PRIMARY,
                        elinewidth=1.3,
                        capsize=3.8,
                        capthick=1.15,
                        alpha=0.92,
                        zorder=4,
                    )
                top_y = max(val, ci_hi) + 3.2
                sign = "+" if val >= 0 else ""
                star = "★" if sig_pos else ""
                x_nudge = -0.05 if su_key == "gm4" else +0.05
                ax.text(
                    cx + x_nudge,
                    top_y,
                    f"{sign}{val:.1f}{star}",
                    ha="center",
                    va="bottom",
                    color=AMBER if (st_key == "v12_full" and sig_pos) else color,
                    fontsize=7.9,
                    fontweight="bold",
                    zorder=5,
                )

    # Compact verified-ablation & flagship KPI footnote strip inside bottom of Panel 1
    kpi_txt = (
        "★ 95% CI > 0  ·  Flagship v12+RootTF: ΔConcMoons -1.55 / -0.59, ΔOwnMoons +1.85 / +1.59, DeepDD -67ms\n"
        "Ablations: PassV4+dd20 Zoo +51.8 [+23.3, +80.7] (Table +276)  ·  dd20 solo: +13.2 GM / +26.8★ Zoo"
    )
    ax.text(
        0.018,
        0.032,
        kpi_txt,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        color=TXT_SECONDARY,
        fontsize=7.05,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=BG_BADGE, edgecolor=BORDER, lw=0.8, alpha=0.95),
        zorder=6,
    )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in STAGE_SPECS], color=TXT_PRIMARY, fontsize=8.3)
    ax.set_ylabel("Δ Elo vs v10 Baseline", color=TXT_SECONDARY, fontsize=9.1)
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(-0.55, len(STAGE_SPECS) - 0.45)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        labels,
        loc="upper left",
        frameon=True,
        facecolor=BG_BADGE,
        edgecolor=BORDER,
        fontsize=7.8,
        labelcolor=TXT_PRIMARY,
    )


def plot_panel2_live_elo(ax: plt.Axes, live: dict[str, Any]) -> None:
    _style_axis(ax)
    _panel_header(
        ax,
        "2. Live PlayOK nickitak Elo Curve",
        f"{live['n_hands']} hands · {live['n_full_matches']} completed matches",
    )

    xs = np.array(live["match_x"], dtype=float)
    ys = np.array(live["match_elo"], dtype=float)
    is_mac = np.array(live["match_is_mac"], dtype=bool)
    places = live["match_place"]
    is_full = live["match_is_full"]

    if xs.size == 0:
        ax.text(0.5, 0.5, "No live_hands.jsonl data", transform=ax.transAxes, ha="center", color=TXT_MUTED)
        return

    y_lo = min(ys.min(), 1060) - 32
    y_hi = max(ys.max(), 1380) + 64

    mac_indices = np.where(is_mac)[0]
    if mac_indices.size > 0:
        split_i = int(mac_indices[0]) - 1
        pre_x, pre_y = xs[: split_i + 1], ys[: split_i + 1]
        mac_x, mac_y = xs[split_i:], ys[split_i:]

        ax.fill_between(pre_x, y_lo, pre_y, color=CYAN, alpha=0.09, zorder=1)
        ax.plot(pre_x, pre_y, color=CYAN, linewidth=2.0, alpha=0.92, label="Pre-Mac-Mini (v7–v10)", zorder=3)

        ax.fill_between(mac_x, y_lo, mac_y, color=EMERALD, alpha=0.15, zorder=1)
        ax.plot(mac_x, mac_y, color=EMERALD, linewidth=2.4, label="Mac Mini v11 Live", zorder=4)
    else:
        ax.fill_between(xs, y_lo, ys, color=CYAN, alpha=0.10, zorder=1)
        ax.plot(xs, ys, color=CYAN, linewidth=2.1, label="Live Elo", zorder=3)

    win_x = [x for x, f, p in zip(xs, is_full, places) if f and p == 1]
    win_y = [y for y, f, p in zip(ys, is_full, places) if f and p == 1]
    if win_x:
        ax.scatter(
            win_x,
            win_y,
            s=25,
            color=AMBER,
            edgecolor=BG_AX,
            linewidth=0.7,
            zorder=5,
            label="1st-Place Match Win",
        )

    deploy_x = live.get("mac_deploy_x")
    deploy_elo = live.get("mac_deploy_elo")
    if deploy_x is not None:
        ax.axvline(deploy_x, color=AMBER, linestyle="--", linewidth=1.4, alpha=0.9, zorder=3)
        ax.text(
            deploy_x + 0.9,
            y_hi - 12,
            f"Mac Mini v11 Deploy ({deploy_elo} Elo)",
            ha="left",
            va="top",
            color=AMBER,
            fontsize=7.9,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", facecolor=BG_BADGE, edgecolor=AMBER, lw=0.85, alpha=0.94),
            zorder=6,
        )

    # All-time peak annotation
    peak_idx = int(np.argmax(ys))
    ax.annotate(
        f"Peak {int(ys[peak_idx])}",
        xy=(xs[peak_idx], ys[peak_idx]),
        xytext=(xs[peak_idx] + 2.5, ys[peak_idx] + 18),
        ha="left",
        va="bottom",
        color=CYAN,
        fontsize=8.1,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=CYAN, lw=0.9, alpha=0.85),
        zorder=6,
    )

    # Mac Mini peak annotation (when distinct from latest)
    if mac_indices.size > 0:
        mac_peak_rel = int(np.argmax(ys[mac_indices]))
        mac_peak_idx = int(mac_indices[mac_peak_rel])
        if mac_peak_idx != len(ys) - 1 and ys[mac_peak_idx] >= ys[-1] + 10:
            ax.annotate(
                f"v11 Peak {int(ys[mac_peak_idx])}",
                xy=(xs[mac_peak_idx], ys[mac_peak_idx]),
                xytext=(xs[mac_peak_idx] - 1.5, ys[mac_peak_idx] + 26),
                ha="right",
                va="bottom",
                color=EMERALD,
                fontsize=7.9,
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=EMERALD, lw=0.85, alpha=0.85),
                zorder=6,
            )

    # Latest Elo point callout (placed cleanly in open space below the terminal marker)
    latest_x, latest_y = xs[-1], ys[-1]
    ax.scatter([latest_x], [latest_y], s=46, color=EMERALD, edgecolor=TXT_PRIMARY, linewidth=1.0, zorder=6)
    mac_delta = (int(latest_y) - int(deploy_elo)) if deploy_elo is not None else 0
    sign = "+" if mac_delta >= 0 else ""
    ax.annotate(
        f"Latest {int(latest_y)}\n({sign}{mac_delta})",
        xy=(latest_x, latest_y),
        xytext=(latest_x - 0.6, latest_y - 68),
        ha="right",
        va="top",
        color=EMERALD,
        fontsize=8.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_BADGE, edgecolor=EMERALD, lw=0.75, alpha=0.90),
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=0.95, alpha=0.85),
        zorder=6,
    )

    win_pct = (100.0 * live["n_first_all"] / live["n_full_matches"]) if live["n_full_matches"] else 0.0
    top2_pct = (100.0 * live["n_top2_all"] / live["n_full_matches"]) if live["n_full_matches"] else 0.0
    mac_win_pct = (100.0 * live["n_mac_first"] / live["n_mac_full"]) if live["n_mac_full"] else 0.0
    badge = (
        f"All-Time: {live['n_first_all']}/{live['n_full_matches']} 1st ({win_pct:.1f}%) · Top-2 {top2_pct:.1f}%\n"
        f"Mac Mini v11: {live['n_mac_first']}/{live['n_mac_full']} 1st ({mac_win_pct:.1f}%) · "
        f"{deploy_elo} → {int(latest_y)} ({sign}{mac_delta}, peak {live['peak_mac']})"
    )
    ax.text(
        0.020,
        0.038,
        badge,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        color=TXT_PRIMARY,
        fontsize=7.55,
        bbox=dict(boxstyle="round,pad=0.33", facecolor=BG_BADGE, edgecolor=BORDER, lw=0.85, alpha=0.94),
        zorder=6,
    )

    ax.set_xlabel("Completed / Rated Match #", color=TXT_SECONDARY, fontsize=9.1)
    ax.set_ylabel("PlayOK Rating (Elo)", color=TXT_SECONDARY, fontsize=9.1)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlim(-0.8, xs[-1] + 2.8)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor=BG_BADGE,
        edgecolor=BORDER,
        fontsize=7.6,
        labelcolor=TXT_PRIMARY,
    )


def plot_panel3_spectator_hist(ax: plt.Axes, spec: dict[str, Any]) -> None:
    _style_axis(ax)
    _panel_header(
        ax,
        "3. High-Elo Spectator Corpus Distribution",
        f"{spec['n_hands']} hands · {spec['n_seats']} seats · μ={spec['mean']:.0f} · max={spec['max']}",
    )

    elos = spec["elos"]
    if elos.size == 0:
        ax.text(0.5, 0.5, "No playok_spectated_hands.jsonl data", transform=ax.transAxes, ha="center", color=TXT_MUTED)
        return

    b_lo = int(min(1500, (int(elos.min()) // 50) * 50))
    b_hi = int(max(2100, ((int(elos.max()) // 50) + 1) * 50))
    bins = np.arange(b_lo, b_hi + 50, 50)
    counts, edges = np.histogram(elos, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])

    colors = []
    for left_e in edges[:-1]:
        if left_e >= 2000:
            colors.append(VIOLET)
        elif left_e >= 1800:
            colors.append(EMERALD)
        elif left_e >= 1700:
            colors.append(CYAN)
        else:
            colors.append(SLATE_BAR)

    bars = ax.bar(
        centers,
        counts,
        width=42.0,
        color=colors,
        alpha=0.86,
        edgecolor="#0d1117",
        linewidth=0.9,
        zorder=3,
    )
    max_c = max(int(counts.max()), 10)
    for bar, c in zip(bars, counts):
        if c > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                c + max_c * 0.018,
                str(int(c)),
                ha="center",
                va="bottom",
                color=TXT_SECONDARY,
                fontsize=7.3,
                fontweight="bold",
                zorder=4,
            )

    y_max = max_c * 1.46
    n = spec["n_seats"]
    thresholds = [
        (1700, spec["ge_1700"], CYAN, 0.96, "right", -8),
        (1800, spec["ge_1800"], EMERALD, 0.96, "left", +8),
        (2000, spec["ge_2000"], VIOLET, 0.96, "left", +8),
    ]
    for thr, cnt, col, y_frac, ha, dx in thresholds:
        pct = 100.0 * cnt / n
        ax.axvline(thr, color=col, linestyle="--", linewidth=1.2, alpha=0.88, zorder=4)
        ax.text(
            thr + dx,
            y_max * y_frac,
            f"≥{thr}\n{cnt} ({pct:.1f}%)",
            ha=ha,
            va="top",
            color=col,
            fontsize=7.6,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_BADGE, edgecolor=col, lw=0.75, alpha=0.92),
            zorder=5,
        )

    if spec["max"] >= 2200:
        max_bin_idx = int(np.where(counts > 0)[0][-1])
        ax.annotate(
            f"Max {spec['max']} GM",
            xy=(centers[max_bin_idx], counts[max_bin_idx] + max_c * 0.06),
            xytext=(centers[max_bin_idx] - 35, max_c * 0.42),
            ha="right",
            va="bottom",
            color=VIOLET,
            fontsize=7.8,
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=VIOLET, lw=1.0, alpha=0.85),
            zorder=5,
        )

    tier_handles = [
        mpatches.Patch(color=SLATE_BAR, label="<1700"),
        mpatches.Patch(color=CYAN, label="1700–1799"),
        mpatches.Patch(color=EMERALD, label="1800–1999"),
        mpatches.Patch(color=VIOLET, label="≥2000 GM"),
    ]
    ax.legend(
        handles=tier_handles,
        loc="upper right",
        frameon=True,
        facecolor=BG_BADGE,
        edgecolor=BORDER,
        fontsize=7.5,
        labelcolor=TXT_PRIMARY,
    )

    ax.set_xlabel("Spectated Player Rating (PlayOK Elo, 50-Elo Bins)", color=TXT_SECONDARY, fontsize=9.1)
    ax.set_ylabel("Seat Observations", color=TXT_SECONDARY, fontsize=9.1)
    ax.set_ylim(0, y_max)
    ax.set_xlim(b_lo - 15, b_hi + 30)


def plot_panel4_perf(
    fig: plt.Figure,
    slot: gridspec.SubplotSpec,
) -> None:
    """Split Panel 4 cleanly into (4a) H100 Speedups, (4b) Rust INT8 SIMD Latency, and (4c) Unseen Wild v4."""
    sub = gridspec.GridSpecFromSubplotSpec(
        3,
        1,
        subplot_spec=slot,
        height_ratios=[0.84, 1.05, 0.96],
        hspace=0.46,
    )
    ax_top = fig.add_subplot(sub[0])
    ax_mid = fig.add_subplot(sub[1])
    ax_bot = fig.add_subplot(sub[2])

    # --- 4a: H100 Throughput Speedup ---
    _style_axis(ax_top)
    _panel_header(ax_top, "4. Compute Scaling, INT8 SIMD & Unseen Wild v4", "H100 · ARM64 NEON · 114 Locked Hands")

    labels_gpu = ["H100 Learner Step\n(55.2k pos/s)", "H100 Rollout Engine\n(5,246 hands/s)"]
    vals_gpu = [3.50, 5.31]
    cols_gpu = [CYAN, EMERALD]
    y_gpu = np.arange(len(labels_gpu))

    ax_top.axvline(1.0, color=TXT_MUTED, linestyle="--", linewidth=1.05, alpha=0.85, zorder=2)
    ax_top.text(1.08, 1.50, "1.0× base", color=TXT_MUTED, fontsize=7.3, va="center", ha="left")

    ax_top.barh(y_gpu, vals_gpu, height=0.56, color=cols_gpu, alpha=0.86, edgecolor="#ffffff22", zorder=3)
    for y_i, v, c in zip(y_gpu, vals_gpu, cols_gpu):
        ax_top.text(
            v + 0.14,
            y_i,
            f"{v:.2f}× speedup",
            va="center",
            ha="left",
            color=c,
            fontsize=8.3,
            fontweight="bold",
            zorder=5,
        )

    ax_top.set_yticks(y_gpu)
    ax_top.set_yticklabels(labels_gpu, color=TXT_PRIMARY, fontsize=7.9)
    ax_top.set_ylim(-0.55, 1.75)
    ax_top.set_xlim(0.0, 6.85)
    ax_top.set_xlabel("H100 v12 Speedup Factor (×)", color=TXT_SECONDARY, fontsize=8.0, labelpad=2)
    ax_top.grid(True, axis="x", color=GRID, linestyle="--", linewidth=0.65)
    ax_top.grid(False, axis="y")

    # --- 4b: Rust INT8 SIMD Inference Latency (log-scale µs) ---
    _style_axis(ax_mid)
    ax_mid.set_xscale("log")

    labels_rt = [
        "V4C D=384 RootTF\n(6.62 MB INT8 SIMD)",
        "PassNetV4Student\n(8-Desc INT8 SIMD)",
        "PlayNetV4Student\n(Rollout INT8 SIMD)",
    ]
    vals_us = [2620.0, 24.0, 4.76]
    cols_rt = [VIOLET, AMBER, EMERALD]
    y_rt = np.arange(len(labels_rt))

    ax_mid.barh(y_rt, vals_us, height=0.56, color=cols_rt, alpha=0.86, edgecolor="#ffffff22", zorder=3)
    ax_mid.plot([2620.0, 4130.0], [0, 0], color=VIOLET, linewidth=3.0, solid_capstyle="round", zorder=4)
    ax_mid.scatter([4130.0], [0], s=30, color=TXT_PRIMARY, edgecolor=VIOLET, linewidth=1.2, zorder=5)

    annots = [
        (4130.0, 0, "2.62–4.13 ms", VIOLET),
        (24.0, 1, "24 µs  (286 triples)", AMBER),
        (4.76, 2, "4.76 µs  (PIMC leaf)", EMERALD),
    ]
    for xv, yv, txt, col in annots:
        ax_mid.text(
            xv * 1.24,
            yv,
            txt,
            va="center",
            ha="left",
            color=col,
            fontsize=8.1,
            fontweight="bold",
            zorder=5,
        )

    ax_mid.set_yticks(y_rt)
    ax_mid.set_yticklabels(labels_rt, color=TXT_PRIMARY, fontsize=7.9)
    ax_mid.set_xlim(1.0, 50000.0)
    ax_mid.set_xticks([1, 10, 100, 1000, 10000])
    ax_mid.set_xticklabels(["1 µs", "10 µs", "100 µs", "1 ms", "10 ms"], color=TXT_SECONDARY, fontsize=7.9)
    ax_mid.set_xlabel("Rust INT8 SIMD Inference Latency (Log Scale)", color=TXT_SECONDARY, fontsize=8.0, labelpad=2)
    ax_mid.grid(True, axis="x", which="major", color=GRID, linestyle="--", linewidth=0.65)
    ax_mid.grid(False, axis="y")

    # --- 4c: Unseen PlayOK Wild (114 Locked Hands, 0 Overlap) Summary Card ---
    ax_bot.set_facecolor(BG_BADGE)
    for spine in ax_bot.spines.values():
        spine.set_color(VIOLET)
        spine.set_linewidth(1.05)
    ax_bot.set_xticks([])
    ax_bot.set_yticks([])

    ax_bot.text(
        0.025,
        0.90,
        "Unseen PlayOK Wild (114 Locked Hands, 0 Overlap) — v10/v11 → v12 RootTF (V4C D=384 INT8, 6.62 MB)",
        transform=ax_bot.transAxes,
        ha="left",
        va="top",
        color=TXT_PRIMARY,
        fontsize=7.65,
        fontweight="bold",
    )

    cards = [
        ("Belief CE (DP)", "0.8358 → 0.8115", "Δ -0.0243  (FP32 0.8106)", CYAN, 0.025),
        ("≥1700 Q♠ Brier", "0.3954 → 0.3198", "Δ -0.0756  (Void 84.7%)", EMERALD, 0.355),
        ("≥1700 Play NLL", "1.3274 → 1.1077", "Δ -0.2197  (Drop-In 1.20)", VIOLET, 0.688),
    ]
    for title_c, main_c, sub_c, col_c, x0 in cards:
        ax_bot.text(
            x0,
            0.66,
            title_c,
            transform=ax_bot.transAxes,
            ha="left",
            va="top",
            color=TXT_MUTED,
            fontsize=7.3,
            fontweight="bold",
        )
        ax_bot.text(
            x0,
            0.42,
            main_c,
            transform=ax_bot.transAxes,
            ha="left",
            va="top",
            color=col_c,
            fontsize=8.5,
            fontweight="bold",
        )
        ax_bot.text(
            x0,
            0.09,
            sub_c,
            transform=ax_bot.transAxes,
            ha="left",
            va="bottom",
            color=TXT_SECONDARY,
            fontsize=7.0,
        )


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def build_dashboard(args: argparse.Namespace) -> Path:
    t0 = time.perf_counter()

    gates = load_boat_gates(args.gate_globs, args.extra_gates_json)
    live = load_live_elo_series(Path(args.live_hands))
    spec = load_spectator_elos(Path(args.spectated_hands))

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica Neue", "Arial"],
            "axes.edgecolor": BORDER,
            "figure.facecolor": BG_FIG,
            "savefig.facecolor": BG_FIG,
        }
    )

    fig = plt.figure(figsize=(16.4, 10.3), dpi=args.dpi, facecolor=BG_FIG)
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.058,
        right=0.978,
        top=0.862,
        bottom=0.068,
        wspace=0.24,
        hspace=0.31,
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])

    plot_panel1_elo_progression(ax1, gates)
    plot_panel2_live_elo(ax2, live)
    plot_panel3_spectator_hist(ax3, spec)
    plot_panel4_perf(fig, gs[1, 1])

    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    fig.text(
        0.058,
        0.960,
        "IronHeart v12 Grand Finale — Flagship V4C D=384 Root Transformer, Boat Gates & Live PlayOK Telemetry",
        color=TXT_PRIMARY,
        fontsize=15.6,
        fontweight="bold",
        ha="left",
        va="top",
    )
    fig.text(
        0.058,
        0.922,
        f"Snapshot: {ts_utc}  ·  Flagship v12+RootTF: +46.1 Elo 4×GM & +27.7 Elo Zoo (both 95% CI > 0)  ·  "
        f"Live: {live['n_hands']} hands ({live['latest_elo']} Elo)  ·  Spectator: {spec['n_hands']} hands ({spec['n_seats']} seats, max {spec['max']})",
        color=TXT_SECONDARY,
        fontsize=9.0,
        ha="left",
        va="top",
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=args.dpi, facecolor=BG_FIG)
    plt.close(fig)

    if args.copy_to:
        dst = Path(args.copy_to)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_path, dst)

    elapsed = time.perf_counter() - t0
    print(
        f"[plot_v12_progress] Wrote {out_path} ({out_path.stat().st_size:,} bytes) in {elapsed:.2f}s | "
        f"live_hands={live['n_hands']} matches={live['n_full_matches']} latest={live['latest_elo']} | "
        f"spec_hands={spec['n_hands']} seats={spec['n_seats']} mean={spec['mean']:.1f} max_elo={spec['max']}"
    )
    return out_path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Render IronHeart v12 Grand Finale 4-panel dashboard PNG.")
    ap.add_argument("--live-hands", default="ml/data/live_hands.jsonl", help="Path to live_hands.jsonl")
    ap.add_argument(
        "--spectated-hands",
        default="ml/data/playok_spectated_hands.jsonl",
        help="Path to playok_spectated_hands.jsonl",
    )
    ap.add_argument(
        "--gate-globs",
        nargs="+",
        default=[
            "logs/boat_gate_*.json",
            "/tmp/gate_v11_final_alphamu_bmix15/summary.json",
            "/tmp/boat_gate_*.json",
            "/tmp/*v12*gate*/summary.json",
            "/tmp/*v12*gate*.json",
        ],
        help="Glob patterns for Boat gate summary JSONs.",
    )
    ap.add_argument(
        "--extra-gates-json",
        default=None,
        help="Optional JSON file providing/overriding Boat gate Elo + 95%% CI entries.",
    )
    ap.add_argument(
        "--out",
        default="ml/opt_reviews/v12_progress_dashboard.png",
        help="Output PNG path.",
    )
    ap.add_argument(
        "--copy-to",
        default=None,
        help="Optional secondary path to copy the rendered PNG to.",
    )
    ap.add_argument("--dpi", type=int, default=180, help="Output PNG DPI (default: 180).")
    return ap.parse_args()


if __name__ == "__main__":
    build_dashboard(parse_args())
