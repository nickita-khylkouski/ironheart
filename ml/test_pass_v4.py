"""Fast CPU unit tests (<5s) for `PassSetTransformerV4` Teacher & `PassNetV4Student`."""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_ML_DIR = str(Path(__file__).resolve().parent)
if _ML_DIR not in sys.path:
    sys.path.insert(0, _ML_DIR)

import ihbn as ihbn_mod
import pass_v4_transformer as pv4
from gpu_env import _EnvTables, deal_hands_gpu
from gpu_models import PassNetGPU, _pass_interaction_features_gpu


def _make_pass_batch(batch_size: int = 8, seed: int = 42, rules_id: int = 3):
    torch.manual_seed(seed)
    dev = torch.device("cpu")
    pre_hands, pass_dir, match_scores = deal_hands_gpu(batch_size, dev, rules_id=rules_id, target_score=75)
    # Ensure non-Hold pass directions L/R/A are all covered
    pass_dir = torch.arange(batch_size, device=dev, dtype=torch.long) % 3
    return pre_hands, pass_dir, match_scores


def test_286_triple_lexicographic_and_permutation_parity():
    """Verify exact 286-triple table parity with Rust `pass_triples()`, `gpu_env`, and arbitrary card permutations."""
    dev = torch.device("cpu")
    tb = _EnvTables.get(dev)
    tri_np = pv4.build_pass_triples_table()
    assert tri_np.shape == (286, 3)
    assert np.array_equal(tri_np, tb.triples.cpu().numpy())

    # Exact lexicographic ordering check: i=0..10, j=i+1..11, k=j+1..12
    expected = [(i, j, k) for i in range(11) for j in range(i + 1, 12) for k in range(j + 1, 13)]
    assert tri_np.tolist() == [list(t) for t in expected]

    # Canonical inverse lookup matches all 6 permutations of each triple
    pre_hands, pass_dir, match_scores = _make_pass_batch(batch_size=6, seed=7)
    t_inp, _, _, hc13 = pv4.extract_pass_v4_inputs(pre_hands, 0, pass_dir, match_scores)
    sample_idx = torch.tensor([0, 17, 64, 142, 231, 285], dtype=torch.long)
    sample_cards = hc13.gather(1, tb.triples[sample_idx])  # [6, 3]
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        got = pv4.canonical_triple_index_of_cards(hc13, sample_cards[:, list(perm)])
        assert torch.equal(got, sample_idx), f"Failed for card perm {perm}"

    # Verify swap_cd_hand_and_triple_perm is an exact involution & matches swapped card sets on all 286 triples
    swp_hc13, _, tri_perm = pv4.swap_cd_hand_and_triple_perm(hc13)
    swp2_hc13, _, tri_perm2 = pv4.swap_cd_hand_and_triple_perm(swp_hc13)
    assert torch.equal(swp2_hc13, hc13), "C<->D swap must be an involution on sorted hands"
    roundtrip = tri_perm2.gather(1, tri_perm)
    assert torch.equal(roundtrip, torch.arange(286).unsqueeze(0).expand_as(roundtrip))

    cd_map = tb.cd_card_perm
    for b in range(hc13.shape[0]):
        orig_cards_286 = hc13[b][tb.triples]       # [286, 3]
        mapped_sets = torch.sort(cd_map[orig_cards_286], dim=1).values
        swp_cards_286 = swp_hc13[b][tb.triples]    # [286, 3]
        matched_sets = swp_cards_286[tri_perm[b]]  # [286, 3]
        assert torch.equal(mapped_sets, matched_sets), f"Triple card-set mismatch at batch {b}"

    # Verify PassSetTransformerV4 is permutation-equivariant to arbitrary ordering of the 13 input cards
    torch.manual_seed(11)
    model = pv4.PassSetTransformerV4(pv4.PassV4TeacherConfig(d_model=128, n_heads=2, d_ff=256, n_layers=2)).eval()
    with torch.no_grad():
        out_orig = model(t_inp)
        # Apply a random permutation to the 13 hand card positions for each deal
        B = hc13.shape[0]
        rand_perm = torch.stack([torch.randperm(13) for _ in range(B)], dim=0)
        inv_perm = torch.empty_like(rand_perm)
        inv_perm.scatter_(1, rand_perm, torch.arange(13).unsqueeze(0).expand(B, 13))
        perm_hc13 = hc13.gather(1, rand_perm)
        perm_inp = pv4.PassTeacherInputs(
            hand_cards_13=perm_hc13,
            pass_dir=t_inp.pass_dir,
            scores_rel=t_inp.scores_rel,
            target_score=t_inp.target_score,
            rules_id=t_inp.rules_id,
            allow_moon_minus_26=t_inp.allow_moon_minus_26,
            qs_breaks_hearts=t_inp.qs_breaks_hearts,
        )
        out_perm = model(perm_inp)
        lut = torch.from_numpy(pv4._TRIPLE_INDEX_LUT_NP)
        tri_map = lut[inv_perm[:, tb.triples[:, 0]], inv_perm[:, tb.triples[:, 1]], inv_perm[:, tb.triples[:, 2]]]
        aligned_scores = out_perm.scores.gather(1, tri_map)
        max_err = (out_orig.scores - aligned_scores).abs().max().item()
        assert max_err < 1e-5, f"Card-order permutation equivariance error too large: {max_err}"


def test_pass_v4_exact_cd_suit_equivariance():
    """Verify `PassSetTransformerV4` is strictly equivariant under Clubs <-> Diamonds swap:
    - All 52 cards when `strict_cd_equivariant=True, include_is_2c=False` (legacy v12 ABI), and
    - All hands without 2♣/2♦ when `strict_cd_equivariant=True, include_is_2c=True` (PassV5 default).
    """
    torch.manual_seed(23)
    cfg_52 = pv4.PassV4TeacherConfig(
        d_model=256, n_heads=4, d_ff=768, n_layers=3, strict_cd_equivariant=True, include_is_2c=False
    )
    model_52 = pv4.PassSetTransformerV4(cfg_52).eval()

    # Craft diverse hands including 2♣, 2♦, club void, diamond void, Q♠, and random deals
    pre_hands, pass_dir, match_scores = _make_pass_batch(batch_size=12, seed=99)
    t_inp, _, _, hc13 = pv4.extract_pass_v4_inputs(pre_hands, 0, pass_dir, match_scores)
    swp_hc13, _, tri_perm = pv4.swap_cd_hand_and_triple_perm(hc13)

    swp_inp = pv4.PassTeacherInputs(
        hand_cards_13=swp_hc13,
        pass_dir=t_inp.pass_dir,
        scores_rel=t_inp.scores_rel,
        target_score=t_inp.target_score,
        rules_id=t_inp.rules_id,
        allow_moon_minus_26=t_inp.allow_moon_minus_26,
        qs_breaks_hearts=t_inp.qs_breaks_hearts,
    )

    with torch.no_grad():
        out_orig = model_52(t_inp)
        out_swp = model_52(swp_inp)

    aligned_scores = out_swp.scores.gather(1, tri_perm)
    aligned_centered = out_swp.centered_scores.gather(1, tri_perm)
    aligned_util = out_swp.util_pred.gather(1, tri_perm)

    score_err = (out_orig.scores - aligned_scores).abs().max().item()
    centered_err = (out_orig.centered_scores - aligned_centered).abs().max().item()
    util_err = (out_orig.util_pred - aligned_util).abs().max().item()
    ctx_err = (out_orig.ctx_emb - out_swp.ctx_emb).abs().max().item()

    assert score_err < 1e-5, f"C<->D score equivariance err={score_err}"
    assert centered_err < 1e-5, f"C<->D centered score err={centered_err}"
    assert util_err < 1e-5, f"C<->D util_pred equivariance err={util_err}"
    assert ctx_err < 1e-5, f"C<->D ctx_emb invariance err={ctx_err}"

    # PassV5 default (include_is_2c=True): exact C<->D equivariance on hands without 2♣ (0) or 2♦ (13)
    model_v5 = pv4.PassSetTransformerV4(
        pv4.PassV4TeacherConfig(d_model=128, n_heads=2, d_ff=256, n_layers=2, strict_cd_equivariant=True, include_is_2c=True)
    ).eval()
    h_no2 = torch.tensor([[1, 2, 10, 14, 15, 24, 26, 27, 36, 39, 40, 49, 51]], dtype=torch.long)
    swp_no2, _, perm_no2 = pv4.swap_cd_hand_and_triple_perm(h_no2)
    mk_inp = lambda h: pv4.PassTeacherInputs(
        hand_cards_13=h,
        pass_dir=torch.tensor([1]),
        scores_rel=torch.tensor([[15.0, 25.0, 40.0, 55.0]]),
        target_score=torch.tensor([75.0]),
        rules_id=torch.tensor([3]),
        allow_moon_minus_26=torch.tensor([1.0]),
        qs_breaks_hearts=torch.tensor([1.0]),
    )
    with torch.no_grad():
        o1 = model_v5(mk_inp(h_no2))
        o2 = model_v5(mk_inp(swp_no2))
    assert (o1.scores - o2.scores.gather(1, perm_no2)).abs().max().item() < 1e-5

    # Verify non-trivial minor-suit discrimination: swapping ONLY one card's minor suit changes scores!
    h_a = torch.tensor([[0, 1, 15, 16, 26, 27, 28, 29, 36, 39, 40, 41, 42]], dtype=torch.long)
    h_b = torch.tensor([[0, 3, 14, 15, 26, 27, 28, 29, 36, 39, 40, 41, 42]], dtype=torch.long)
    inp_a = pv4.PassTeacherInputs(
        hand_cards_13=h_a,
        pass_dir=torch.tensor([0]),
        scores_rel=torch.tensor([[10.0, 20.0, 30.0, 40.0]]),
        target_score=torch.tensor([75.0]),
        rules_id=torch.tensor([3]),
        allow_moon_minus_26=torch.tensor([1.0]),
        qs_breaks_hearts=torch.tensor([1.0]),
    )
    inp_b = pv4.PassTeacherInputs(
        hand_cards_13=h_b,
        pass_dir=inp_a.pass_dir,
        scores_rel=inp_a.scores_rel,
        target_score=inp_a.target_score,
        rules_id=inp_a.rules_id,
        allow_moon_minus_26=inp_a.allow_moon_minus_26,
        qs_breaks_hearts=inp_a.qs_breaks_hearts,
    )
    with torch.no_grad():
        diff_same_vs_cross = (model_52(inp_a).scores - model_52(inp_b).scores).abs().max().item()
    assert diff_same_vs_cross > 1e-3, "SuitPoolMix must distinguish same-minor vs cross-minor holdings"


def test_relative_seat_rotation_invariance():
    """Verify Teacher & Student are strictly invariant to absolute seat rotation."""
    pre_hands, pass_dir, match_scores = _make_pass_batch(batch_size=6, seed=101)
    torch.manual_seed(5)
    teacher = pv4.PassSetTransformerV4(pv4.PassV4TeacherConfig(d_model=128, n_heads=2, d_ff=256, n_layers=2)).eval()
    student = pv4.PassNetV4Student(pv4.PassV4StudentConfig(bag_d=64, ctx_d=128, bridge_teacher_dim=128)).eval()

    t_ref, h52_ref, g54_ref, hc13_ref = pv4.extract_pass_v4_inputs(pre_hands, 0, pass_dir, match_scores)
    with torch.no_grad():
        tout_ref = teacher(t_ref)
        sout_ref = student(h52_ref, g54_ref, hc13_ref, pass_dir)

    for shift in (1, 2, 3):
        inv_perm = torch.tensor([(a - shift) & 3 for a in range(4)], dtype=torch.long)
        rot_hands = pre_hands[:, inv_perm, :]
        rot_scores = match_scores[:, inv_perm]
        t_rot, h52_rot, g54_rot, hc13_rot = pv4.extract_pass_v4_inputs(rot_hands, shift, pass_dir, rot_scores)
        with torch.no_grad():
            tout_rot = teacher(t_rot)
            sout_rot = student(h52_rot, g54_rot, hc13_rot, pass_dir)
        assert torch.allclose(tout_ref.scores, tout_rot.scores, atol=1e-6)
        assert torch.allclose(sout_ref, sout_rot, atol=1e-6)


def test_unmasked_sdpa_and_16_token_alignment():
    """Verify every SDPA call uses `attn_mask=None`, `S=16`, and `head_dim=64` for H100 FlashAttention MFU."""
    pre_hands, pass_dir, match_scores = _make_pass_batch(batch_size=4, seed=17)
    t_inp, _, _, _ = pv4.extract_pass_v4_inputs(pre_hands, 0, pass_dir, match_scores)
    model = pv4.PassSetTransformerV4(pv4.PassV4TeacherConfig()).eval()

    calls = []
    orig_sdpa = F.scaled_dot_product_attention

    def _spy_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, **kwargs):
        calls.append((tuple(q.shape), tuple(k.shape), tuple(v.shape), attn_mask))
        return orig_sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, **kwargs)

    F.scaled_dot_product_attention = _spy_sdpa
    try:
        with torch.no_grad():
            out = model(t_inp)
    finally:
        F.scaled_dot_product_attention = orig_sdpa

    assert out.scores.shape == (4, 286)
    assert len(calls) == model.cfg.n_layers == 3
    for q_s, k_s, v_s, mask in calls:
        assert mask is None, "SDPA must be strictly unmasked (attn_mask=None) for FlashAttention/cuDNN!"
        assert q_s == (4, 4, 16, 64)
        assert k_s == (4, 4, 16, 64)
        assert v_s == (4, 4, 16, 64)


def test_student_warm_start_qat_and_ihbn_parity():
    """Verify warm-start parity from `PassNetGPU`, `.ihbn` round-trip, and bit-exact INT8 QAT reference match."""
    torch.manual_seed(31)
    pre_hands, pass_dir, match_scores = _make_pass_batch(batch_size=4, seed=41)
    _, h52, g54, hc13 = pv4.extract_pass_v4_inputs(pre_hands, 0, pass_dir, match_scores, rules_id=3)

    # 1) Function-preserving warm-start from v3 `PassNetGPU (64->128)` -> widened `PassNetV4Student (128->192)`
    v3_pass = PassNetGPU(bag_d=64, ctx_d=128).eval()
    v4_student = pv4.PassNetV4Student(pv4.PassV4StudentConfig(bag_d=128, ctx_d=192, with_triple_res=True)).eval()
    v4_student.warm_start_from_v3(v3_pass)
    with torch.no_grad():
        s_v3 = v3_pass(h52, g54, hc13, pass_dir)
        s_v4 = v4_student(h52, g54, hc13, pass_dir)
    ws_err = (s_v3 - s_v4).abs().max().item()
    assert ws_err < 1e-5, f"Warm-start parity mismatch: {ws_err}"

    # 2) Drop-in 5-descriptor `.ihbn` export & bit-exact INT8 integer-reference parity
    compat = pv4.PassNetV4Student(pv4.PassV4StudentConfig(bag_d=64, ctx_d=128, with_triple_res=False)).eval()
    compat.warm_start_from_v3(v3_pass)
    raw = compat.export_ihbn_compat(rules_id=3)
    parsed = ihbn_mod.read_ihbn(raw)
    assert parsed["model_kind"] == ihbn_mod.MODEL_KIND_PASS
    assert len(parsed["descriptors"]) == 5

    # Compare Python QAT forward vs exact integer-reference `ihbn.py` kernels (mirrors Rust `nnue.rs`)
    compat.qat = True
    with torch.no_grad():
        qat_scores = compat(h52, g54, hc13, pass_dir).numpy()

    ds = parsed["descriptors"]
    tb = _EnvTables.get(torch.device("cpu"))
    triples = pv4.build_pass_triples_table()
    inter_all = _pass_interaction_features_gpu(hc13, tb).numpy()
    for b in range(h52.shape[0]):
        hand_cards = hc13[b].tolist()
        bag_idx = hand_cards + g54[b].tolist()
        h_bag = ihbn_mod.embedding_bag_crelu(ds[0], bag_idx)
        z = ihbn_mod.crelu(ihbn_mod.affine(ds[1], h_bag))
        a = ihbn_mod.affine(ds[2], z)
        g = ihbn_mod.affine(ds[3], z)
        d = int(pass_dir[b].item())
        p_rows = [
            d * 1326 + (hand_cards[j] * (hand_cards[j] - 1) // 2 + hand_cards[i])
            for i in range(13)
            for j in range(i + 1, 13)
        ]
        p_vals = ihbn_mod.affine_gather_rows(ds[4], z, p_rows)
        pair_mat = np.zeros((13, 13), dtype=np.float32)
        n = 0
        for i in range(13):
            for j in range(i + 1, 13):
                pair_mat[i, j] = p_vals[n]
                n += 1
        ref_scores = np.empty(286, dtype=np.float32)
        for t, (i, j, k) in enumerate(triples):
            ref_scores[t] = (
                a[hand_cards[i]]
                + a[hand_cards[j]]
                + a[hand_cards[k]]
                + pair_mat[i, j]
                + pair_mat[i, k]
                + pair_mat[j, k]
                + float(np.dot(g, inter_all[b, t]))
            )
        int8_err = float(np.max(np.abs(qat_scores[b] - ref_scores)))
        assert int8_err < 1e-4, f"INT8 QAT vs ihbn integer-ref mismatch: {int8_err}"

    # 3) Verify 8-descriptor V4 Student QAT vs manual INT8 integer-reference parity on triple_res head
    with torch.no_grad():
        v4_student.triple_out.weight.normal_(0.0, 0.25)
        v4_student.triple_out.bias.normal_(0.0, 0.05)
    v4_student.qat = True
    kp = pv4.compute_kept_profile_24(hc13)
    with torch.no_grad():
        v4_qat_scores = v4_student(h52, g54, hc13, pass_dir, kept_profile_24=kp).numpy()
    descs_v4 = v4_student.build_ihbn_descriptors()
    assert len(descs_v4) == 8
    assert 900_000 < v4_student.ihbn_size_bytes() < 1_500_000

    # Check batch item 0 full 8-descriptor integer reference
    hand_cards = hc13[0].tolist()
    bag_idx = hand_cards + g54[0].tolist()
    h_bag = ihbn_mod.embedding_bag_crelu(descs_v4[0], bag_idx)
    z = ihbn_mod.crelu(ihbn_mod.affine(descs_v4[1], h_bag))
    a = ihbn_mod.affine(descs_v4[2], z)
    g = ihbn_mod.affine(descs_v4[3], z)
    d = int(pass_dir[0].item())
    p_rows = [
        d * 1326 + (hand_cards[j] * (hand_cards[j] - 1) // 2 + hand_cards[i])
        for i in range(13)
        for j in range(i + 1, 13)
    ]
    p_vals = ihbn_mod.affine_gather_rows(descs_v4[4], z, p_rows)
    pair_mat = np.zeros((13, 13), dtype=np.float32)
    n = 0
    for i in range(13):
        for j in range(i + 1, 13):
            pair_mat[i, j] = p_vals[n]
            n += 1
    g_ctx = ihbn_mod.affine(descs_v4[5], z)
    kp0 = kp[0].numpy()
    ref_v4 = np.empty(286, dtype=np.float32)
    for t, (i, j, k) in enumerate(triples):
        base_s = (
            a[hand_cards[i]]
            + a[hand_cards[j]]
            + a[hand_cards[k]]
            + pair_mat[i, j]
            + pair_mat[i, k]
            + pair_mat[j, k]
            + float(np.dot(g, inter_all[0, t]))
        )
        g_kp = ihbn_mod.affine(descs_v4[6], kp0[t])
        h_tri = ihbn_mod.crelu(g_ctx + g_kp)
        res = float(ihbn_mod.affine(descs_v4[7], h_tri)[0])
        ref_v4[t] = base_s + res
    v4_int8_err = float(np.max(np.abs(v4_qat_scores[0] - ref_v4)))
    assert v4_int8_err < 1e-4, f"V4 8-desc INT8 QAT vs integer-ref mismatch: {v4_int8_err}"


def test_pass_v4_smoke_loss_and_gradients():
    """Verify `pass_v4_smoke_loss` produces finite losses, full gradient flow, and decreases under AdamW."""
    torch.manual_seed(55)
    pre_hands, pass_dir, match_scores = _make_pass_batch(batch_size=8, seed=55)
    t_inp, h52, g54, _ = pv4.extract_pass_v4_inputs(pre_hands, 0, pass_dir, match_scores)

    teacher = pv4.PassSetTransformerV4(pv4.PassV4TeacherConfig(d_model=128, n_heads=2, d_ff=256, n_layers=2))
    student = pv4.PassNetV4Student(pv4.PassV4StudentConfig(bag_d=64, ctx_d=128, bridge_teacher_dim=128))
    opt_t = torch.optim.AdamW(teacher.parameters(), lr=5e-4)
    opt_s = torch.optim.AdamW(student.parameters(), lr=2e-3)

    losses_0 = pv4.pass_v4_smoke_loss(teacher, student, t_inp, h52, g54)
    for k, v in losses_0.items():
        assert torch.isfinite(v), f"Non-finite loss {k}={v}"

    opt_t.zero_grad(set_to_none=True)
    opt_s.zero_grad(set_to_none=True)
    losses_0["total"].backward()

    # Every trainable parameter in Teacher & Student must receive finite gradients
    for name, p in list(teacher.named_parameters()) + list(student.named_parameters()):
        assert p.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"

    # Step 1: update Teacher alone -> teacher_dmc must strictly decrease
    opt_t.step()
    losses_after_t = pv4.pass_v4_smoke_loss(teacher, student, t_inp, h52, g54)
    assert float(losses_after_t["teacher_dmc"].item()) < float(losses_0["teacher_dmc"].item()), (
        f"Expected teacher_dmc to decrease: {losses_0['teacher_dmc'].item():.4f} -> "
        f"{losses_after_t['teacher_dmc'].item():.4f}"
    )

    # Step 2: update Student against frozen Teacher -> student_total must strictly decrease
    opt_s.zero_grad(set_to_none=True)
    losses_after_t["student_total"].backward()
    opt_s.step()
    losses_after_s = pv4.pass_v4_smoke_loss(teacher, student, t_inp, h52, g54)
    assert float(losses_after_s["student_total"].item()) < float(losses_after_t["student_total"].item()), (
        f"Expected student_total to decrease: {losses_after_t['student_total'].item():.4f} -> "
        f"{losses_after_s['student_total'].item():.4f}"
    )


def test_parameter_counts_and_sizes():
    """Verify exact parameter counts & INT8 `.ihbn` footprints match design targets."""
    teacher = pv4.PassSetTransformerV4()
    student_v4 = pv4.PassNetV4Student(pv4.PassV4StudentConfig(bag_d=128, ctx_d=192, with_triple_res=True))
    student_compat = pv4.PassNetV4Student(
        pv4.PassV4StudentConfig(bag_d=64, ctx_d=128, with_triple_res=False, bridge_teacher_dim=0)
    )

    t_params = pv4.count_parameters(teacher)
    s4_params = pv4.count_parameters(student_v4)
    sc_params = pv4.count_parameters(student_compat)
    s4_bytes = student_v4.ihbn_size_bytes()
    sc_bytes = student_compat.ihbn_size_bytes()

    assert 2_000_000 < t_params < 4_500_000, f"Unexpected teacher params: {t_params}"
    assert 1_000_000 < s4_params < 1_500_000, f"Unexpected V4 student params: {s4_params}"
    assert 700_000 < sc_params < 800_000, f"Unexpected compat student params: {sc_params}"
    assert s4_bytes < 1_400_000, f"V4 student .ihbn too large: {s4_bytes}"
    assert sc_bytes < 800_000, f"Compat student .ihbn too large: {sc_bytes}"


def test_pass_v5_is_2c_distinguishability():
    """Verify PassV5 default (`include_is_2c=True`) distinguishes 2♣ from 2♦ even when `strict_cd_equivariant=True`."""
    torch.manual_seed(77)
    cfg = pv4.PassV4TeacherConfig(
        d_model=128, n_heads=2, d_ff=256, n_layers=2, strict_cd_equivariant=True, include_is_2c=True
    )
    model = pv4.PassSetTransformerV4(cfg).eval()

    # Hand with 2♣ (0) and NO 2♦ (13); C<->D swap turns 2♣ -> 2♦!
    h_with_2c = torch.tensor([[0, 2, 5, 14, 16, 26, 27, 36, 39, 40, 41, 49, 51]], dtype=torch.long)
    h_with_2d, _, tri_perm = pv4.swap_cd_hand_and_triple_perm(h_with_2c)
    assert bool((h_with_2c == 0).any()) and not bool((h_with_2d == 0).any())
    assert bool((h_with_2d == 13).any())

    def _mk(h: torch.Tensor) -> pv4.PassTeacherInputs:
        return pv4.PassTeacherInputs(
            hand_cards_13=h,
            pass_dir=torch.tensor([0]),
            scores_rel=torch.tensor([[10.0, 20.0, 30.0, 40.0]]),
            target_score=torch.tensor([75.0]),
            rules_id=torch.tensor([3]),
            allow_moon_minus_26=torch.tensor([1.0]),
            qs_breaks_hearts=torch.tensor([1.0]),
        )

    with torch.no_grad():
        out_2c = model(_mk(h_with_2c))
        out_2d = model(_mk(h_with_2d))
    diff = (out_2c.scores - out_2d.scores.gather(1, tri_perm)).abs().max().item()
    assert diff > 1e-3, f"PassV5 must distinguish 2♣ from 2♦, got max_diff={diff}"


def test_pass_v5_abs_gap_non_redundancy():
    """Verify `_build_score_context_feats` replaces redundant `rel_gap==-rel_s` with non-redundant `abs_gap` + `bust_danger`."""
    torch.manual_seed(88)
    model = pv4.PassSetTransformerV4(
        pv4.PassV4TeacherConfig(d_model=128, n_heads=2, d_ff=256, n_layers=2, use_abs_gap_score_ctx=True)
    ).eval()

    hc13 = torch.tensor([[0, 2, 5, 14, 16, 26, 27, 36, 39, 40, 41, 49, 51]], dtype=torch.long)
    # Identical relative score differences [-7.5, -2.5, +2.5, +7.5], totally different bust proximity at tgt=75!
    inp_early = pv4.PassTeacherInputs(
        hand_cards_13=hc13,
        pass_dir=torch.tensor([1]),
        scores_rel=torch.tensor([[0.0, 5.0, 10.0, 15.0]]),
        target_score=torch.tensor([75.0]),
        rules_id=torch.tensor([3]),
        allow_moon_minus_26=torch.tensor([1.0]),
        qs_breaks_hearts=torch.tensor([1.0]),
    )
    inp_bust = pv4.PassTeacherInputs(
        hand_cards_13=hc13,
        pass_dir=torch.tensor([1]),
        scores_rel=torch.tensor([[55.0, 60.0, 65.0, 70.0]]),
        target_score=torch.tensor([75.0]),
        rules_id=torch.tensor([3]),
        allow_moon_minus_26=torch.tensor([1.0]),
        qs_breaks_hearts=torch.tensor([1.0]),
    )

    f_early = model._build_score_context_feats(inp_early)
    f_bust = model._build_score_context_feats(inp_bust)
    assert f_early.shape == (1, pv4.NUM_SCORE_CTX_FEATS) == (1, 20)

    # Confirm rel_s (dims 4:8) is identical while abs_gap (dims 8:12) and bust_danger (dims 12:16) differ strongly!
    assert torch.allclose(f_early[:, 4:8], f_bust[:, 4:8], atol=1e-6)
    assert not torch.allclose(f_early[:, 8:12], -f_early[:, 4:8], atol=1e-2), "abs_gap must NOT equal -rel_s!"
    assert (f_early[:, 8:12] - f_bust[:, 8:12]).abs().min().item() > 0.4
    assert torch.equal(f_early[:, 12:16], torch.zeros((1, 4)))
    assert torch.equal(f_bust[:, 12:16], torch.ones((1, 4)))

    with torch.no_grad():
        s_early = model(inp_early).scores
        s_bust = model(inp_bust).scores
    assert (s_early - s_bust).abs().max().item() > 1e-3


def test_pass_v5_post_pass_delta_features():
    """Analytically spot-check exact 286-triple post-pass structural delta features Δ(i,j,k)."""
    # Hand (13 cards):
    #   Clubs (2):    2♣ (0), 5♣ (3)
    #   Diamonds (2): 3♦ (14), K♦ (24)
    #   Spades (4):   2♠ (26), Q♠ (36), K♠ (37), A♠ (38)  (only 1 spade below Q♠!)
    #   Hearts (5):   2♥ (39), J♥ (48), Q♥ (49), K♥ (50), A♥ (51)
    hc13 = torch.tensor([[0, 3, 14, 24, 26, 36, 37, 38, 39, 48, 49, 50, 51]], dtype=torch.long)
    deltas = pv4.compute_post_pass_delta_features(hc13, include_is_2c=True)
    assert deltas.shape == (1, 286, pv4.NUM_POST_PASS_DELTA_FEATS)
    assert torch.isfinite(deltas).all()

    # Case 1: Pass (2♣, 5♣, Q♠) -> clubs newly void (1 void), passed_2c=1, passed_qs=1, kept A♠/K♠ unprotected (1 low spade < 2)!
    t1 = int(pv4.canonical_triple_index_of_cards(hc13, torch.tensor([[0, 3, 36]])).item())
    d1 = deltas[0, t1]
    assert abs(float(d1[0]) - 1.0 / 3.0) < 1e-6  # n_voids_created / 3
    assert float(d1[1]) == 1.0                   # minor_void_created (C void)
    assert float(d1[2]) == 1.0                   # non_spade_void_created
    assert float(d1[4]) == 0.0 and float(d1[5]) == 1.0  # kept_2c=0, passed_2c=1
    assert float(d1[7]) == 1.0                   # passed_qs=1
    assert float(d1[8]) == 0.0                   # kept_qs_unprot=0
    assert float(d1[9]) == 1.0 and float(d1[10]) == 1.0  # kept_as_unprot=1, kept_ks_unprot=1 (only 1 low spade!)
    assert float(d1[11]) > 0.9                   # spade_guard_deficit = clamp((4-1)/3, 0, 1) = 1.0

    # Case 2: Pass (5♣, 3♦, K♦) -> diamonds void + kept 2♣ as singleton club!
    t2 = int(pv4.canonical_triple_index_of_cards(hc13, torch.tensor([[3, 14, 24]])).item())
    d2 = deltas[0, t2]
    assert float(d2[1]) == 1.0                   # diamond void
    assert float(d2[4]) == 1.0                   # kept_2c=1
    assert float(d2[6]) == 1.0                   # kept_2c_singleton_club=1!
    assert float(d2[8]) == 1.0                   # kept Q♠ with only 1 low spade (<3) -> unprotected!

    # Case 3: Pass (Q♥, K♥, A♥) -> high-heart delta == -1.0, kept_hi_hearts == 0, kept_hi_heart_exposure == 0
    t3 = int(pv4.canonical_triple_index_of_cards(hc13, torch.tensor([[49, 50, 51]])).item())
    d3 = deltas[0, t3]
    assert abs(float(d3[13]) - 0.0) < 1e-6       # kept_hi_hearts = 0
    assert abs(float(d3[15]) - 0.0) < 1e-6       # kept_hi_heart_exposure = 0
    assert abs(float(d3[16]) - (-1.0)) < 1e-6    # delta_hi_hearts = -3/3 = -1.0

    # Case 4: Pass (2♣, 5♣, 2♥) -> kept hearts are ALL high (J♥, Q♥, K♥, A♥, zero 2♥..8♥) + high moon viability!
    t4 = int(pv4.canonical_triple_index_of_cards(hc13, torch.tensor([[0, 3, 39]])).item())
    d4 = deltas[0, t4]
    assert float(d4[17]) == 1.0                  # kept_hearts_all_high=1
    assert float(d4[21]) == 1.0                  # kept_heart_honor_ctrl = 4/4
    assert float(d4[22]) == 1.0                  # kept_spade_boss_ctrl = 3/3
    assert float(d4[23]) > 0.75                  # high moon_viability_score!

    # Case 5: include_is_2c=False zeroes dims 4..6 for strict 52-card C<->D equivariance
    deltas_no2c = pv4.compute_post_pass_delta_features(hc13, include_is_2c=False)
    assert torch.equal(deltas_no2c[:, :, 4:7], torch.zeros((1, 286, 3)))


def test_pass_v5_trainer_cpu_smoke(tmp_path: Path | None = None):
    """End-to-end fast CPU smoke test of `train_pass_v5.py` (CRN Q♠-stratified + V4C + Student .ihbn + Diagnostics)."""
    import tempfile
    import train_pass_v5 as tp5

    # 1) Verify Q♠-stratified CRN world placement (exact 1/3 per opponent seat when seat 0 lacks Q♠)
    dev = torch.device("cpu")
    gen = torch.Generator(device=dev).manual_seed(123)
    pre_hands, _, _ = deal_hands_gpu(16, dev, rules_id=3, target_score=75, generator=gen)
    my_hands = pre_hands[:, 0, :]
    worlds = tp5.sample_qs_stratified_crn_worlds(my_hands, n_worlds=12, generator=gen)
    assert worlds.shape == (16, 12, 4, 52)
    assert torch.equal(worlds.sum(dim=3), torch.full((16, 12, 4), 13))
    assert torch.equal(worlds.sum(dim=2), torch.ones((16, 12, 52), dtype=torch.long))
    for b in range(16):
        if not bool(my_hands[b, pv4.QS_INDEX]):
            qs_counts = worlds[b, :, 1:, pv4.QS_INDEX].sum(dim=0).tolist()
            assert qs_counts == [4, 4, 4], f"Expected exact [4, 4, 4] Q♠ stratification, got {qs_counts}"

    # 2) Verify 24-candidate selection returns strictly distinct indices per deal
    pdir = torch.arange(16, dtype=torch.long) % 3
    mscores = tp5.sample_realistic_match_scores(16, 75, dev, generator=gen)
    _, _, _, hc13 = pv4.extract_pass_v4_inputs(pre_hands, 0, pdir, mscores)
    cands = tp5.select_pass_v5_candidates(
        hc13, torch.randn((16, 286)), pdir, k_model=12, k_tactical=6, k_random=6, explore_eps=0.1, generator=gen
    )
    assert cands.shape == (16, 24)
    for b in range(16):
        assert len(set(cands[b].tolist())) == 24

    # 3) Run full PassV5 CPU smoke pipeline -> verify Teacher ckpt, Student .ihbn (ARCH_ID_PASS_V4), and diagnostics
    work_dir = Path(tmp_path) if tmp_path is not None else Path(tempfile.mkdtemp(prefix="pass_v5_test_"))
    cfg = tp5.build_smoke_config(seed=321)
    summary = tp5.train_pass_v5(
        cfg,
        v4c_ckpt=None,
        human_bundle_path=None,
        out_dir=work_dir,
        out_ihbn=work_dir / "pass_v5_smoke.ihbn",
        smoke=True,
        device=dev,
    )
    assert math.isfinite(summary["initial_loss"]) and math.isfinite(summary["final_loss"])
    assert (work_dir / "pass_v5_teacher.pt").exists()
    ihbn_file = work_dir / "pass_v5_smoke.ihbn"
    assert ihbn_file.exists()
    parsed = pv4.read_ihbn_pass_v4(ihbn_file.read_bytes())
    assert parsed["arch_id"] == pv4.ARCH_ID_PASS_V4
    assert len(parsed["descriptors"]) == 8
    assert summary["distill"]["int8_parity_max_diff"] < 1e-4
    for d_name in ("Left", "Right", "Across"):
        assert d_name in summary["validation"]["teacher_dir_diag"]
        assert d_name in summary["validation"]["student_dir_diag"]
        for key in ("qs_pass_rate", "qs_unprot_pass_rate", "as_unprot_pass_rate", "ks_unprot_pass_rate"):
            assert key in summary["validation"]["student_dir_diag"][d_name]


def test_export_v4_ihbn_distill_primitives():
    """Verify export_v4_ihbn.py Phase 0C-2 fixes: detached base_u parity, C<->D trick>=1 swap, value support masks, OP_META_U32[16]/[17]."""
    import export_v4_ihbn as ev4
    from arch_v4_transformer import PlayNetV4Student, V4StudentConfig
    from arch_v4_variants import SuitEquivariantAxialHybrid, V4CConfig
    from gpu_env import (
        apply_passes_gpu,
        encode_play_obs_gpu,
        heuristic_pass_gpu,
        heuristic_play_gpu,
        legal_mask_gpu,
        step_gpu,
    )
    from gpu_search import GPUUtilityTable, outcome_context_gpu

    dev = torch.device("cpu")
    torch.manual_seed(19)

    # 1) Detached base_u forward matches INT8 Rust-mirror v4_student_int8_forward with exact parity
    util_table = GPUUtilityTable().to(dev)
    pre_hands, pdir, mscores = deal_hands_gpu(4, dev, rules_id=3, target_score=75)
    passes = heuristic_pass_gpu(pre_hands, pdir)
    state = apply_passes_gpu(pre_hands, pdir, passes, mscores, rules_id=3, target_score=75)
    for _ in range(4):
        step_gpu(state, heuristic_play_gpu(state, legal_mask_gpu(state)))
    actor = state.current_actor
    octx = outcome_context_gpu(state, seat=actor)

    student = PlayNetV4Student(
        V4StudentConfig(bag_d=64, trick_bag_d=64, h1=64, h2=64, h3=64, util_hidden=64, util_res_flags=1)
    ).eval()
    student.qat = True
    raw, meta_s = ev4.export_v4_student_ihbn(student, rules_id=3)
    parsed = ev4.read_ihbn_v4(raw)
    assert meta_s["util_res_flags"] == 1
    assert parsed["arch_id"] == ev4.ARCH_ID_PLAY_V4
    assert int(parsed["descriptors"][-1]["words"][0]) == 1 if parsed["descriptors"][-1]["op"] == ev4.OP_META_U32 else True

    legal = legal_mask_gpu(state)
    d208, s106, tac24, _ = encode_play_obs_gpu(state, seat=actor, legal_mask=legal)
    tr_sp = torch.zeros((4, 52), dtype=torch.long)
    sctx = torch.randn((4, 16))
    sctx_orig = sctx.clone()
    scores_rel = mscores.float()
    dom_b = torch.ones((4, 52, 3), dtype=torch.bool)

    with torch.no_grad():
        s_out, base_u = ev4._forward_v4_student_with_base_u(
            student,
            d208,
            s106,
            tac24,
            tr_sp=tr_sp,
            sctx=sctx,
            octx=octx,
            scores_rel=scores_rel,
            target_score=75,
            util_table=util_table,
            rules_id=3,
            legal_mask=legal,
            domain_mask=dom_b,
            use_base_u=True,
            n_u_samples=16,
        )
        assert base_u is not None and base_u.shape == (4, 4)
        assert not base_u.requires_grad
        assert torch.equal(sctx, sctx_orig), "Input score_ctx must not be mutated in-place"
        assert (s_out.utility_pred >= 0.0).all() and (s_out.utility_pred <= 1.0).all()

    # 2) Value support masks properly disallow impossible moon seats when 2 players have hearts
    octx_two = {k: v.clone() for k, v in octx.items()}
    octx_two["h"] = torch.tensor([[2, 1, 0, 0], [0, 0, 0, 0], [0, 5, 0, 0], [1, 0, 1, 0]], dtype=torch.long)
    octx_two["table_hearts"] = torch.zeros(4, dtype=torch.long)
    octx_two["queen_completed"] = torch.tensor([-1, -1, 1, -1], dtype=torch.long)
    octx_two["queen_bundled"] = torch.zeros(4, dtype=torch.bool)
    cls_ok, comp_ok = ev4.compute_value_support_masks(octx_two, ev4.ValueLossGPU().to(dev))
    assert cls_ok.shape == (4, 5) and comp_ok.shape == (4, 144)
    assert cls_ok[0].tolist() == [True, False, False, False, False]
    assert cls_ok[3].tolist() == [True, False, False, False, False]
    assert cls_ok[2].tolist() == [True, False, True, False, False]

    # 3) _swap_cd_distill_student_batch: trick==0 untouched, trick>=1 exact involution!
    B = 4
    dom_u8 = torch.full((B, 52), 7, dtype=torch.uint8)
    owner = torch.zeros((B, 52), dtype=torch.long)
    t_pol = torch.randn((B, 52))
    t_bel = torch.randn((B, 52, 3))
    trick_idx = torch.tensor([0, 0, 3, 7], dtype=torch.long)
    flip_all = torch.ones((B,), dtype=torch.bool)
    swp1 = ev4._swap_cd_distill_student_batch(
        d208, s106, tac24, tr_sp, legal, dom_b, dom_u8, owner, t_pol, t_bel, trick_idx, flip_all
    )
    # Trick 0 rows (0, 1) must be 100% untouched!
    assert torch.equal(swp1[0][:2], d208[:2])
    assert torch.equal(swp1[8][:2], t_pol[:2])
    # Trick >= 1 rows (2, 3) must be an exact involution under a second C<->D swap!
    swp2 = ev4._swap_cd_distill_student_batch(*swp1, trick_idx, flip_all)
    assert torch.allclose(swp2[0], d208)
    assert torch.equal(swp2[1], s106)
    assert torch.allclose(swp2[2], tac24)
    assert torch.equal(swp2[4], legal)
    assert torch.allclose(swp2[8], t_pol)
    assert torch.allclose(swp2[9], t_bel)

    # 4) export_v4c_axial_ihbn writes OP_META_U32[16]=util_res_flags and [17]=grid_feat_dim
    v4c = SuitEquivariantAxialHybrid(
        V4CConfig(
            d_model=64,
            n_heads=1,
            d_ff=128,
            n_stem_blocks=1,
            n_axial_layers=1,
            n_hist_layers=1,
            n_card_layers=1,
            utility_hidden=64,
        )
    ).eval()
    v4c.use_base_u_residual = True
    raw_v4c, meta_v4c = ev4.export_v4c_axial_ihbn(v4c, rules_id=3)
    parsed_v4c = ev4.read_ihbn_v4(raw_v4c)
    meta_u32 = parsed_v4c["descriptors"][0]["words"]
    assert int(meta_u32[16]) == 1 and meta_v4c["util_res_flags"] == 1
    assert int(meta_u32[17]) == int(v4c.grid_in_proj.weight.shape[1]) and meta_v4c["grid_feat_dim"] == int(v4c.grid_in_proj.weight.shape[1])


def test_pass_v5_moon_preservation_and_anti_moon_feed():
    """Verify PassV5 moon-hand preservation, anti-moon-feed scoring, baseline anchor injection, and PlayNetGPU rollouts."""
    import train_pass_v5 as tp5
    from gpu_env import apply_passes_gpu, heuristic_pass_gpu
    from gpu_search import GPUUtilityTable

    dev = torch.device("cpu")
    gen = torch.Generator(device=dev).manual_seed(909)

    # 1) Constructed moon hand (strong hearts + aces + Q♠ + 3 low club/diamond junk cards):
    #    Clubs: 2♣(0), 3♣(1), A♣(12)
    #    Diamonds: 2♦(13), A♦(25)
    #    Spades: Q♠(36), A♠(38)
    #    Hearts: 9♥(46), 10♥(47), J♥(48), Q♥(49), K♥(50), A♥(51)
    moon_hc = torch.tensor([[0, 1, 12, 13, 25, 36, 38, 46, 47, 48, 49, 50, 51]], dtype=torch.long)
    # Dangerous non-moon hand holding A♥, K♥, Q♥, Q♠ plus low/mid clubs/diamonds:
    #    Clubs: 2♣(0), 4♣(2), 7♣(5), 9♣(7)
    #    Diamonds: 3♦(14), 6♦(17), 8♦(19)
    #    Spades: 2♠(26), 5♠(29), Q♠(36)
    #    Hearts: Q♥(49), K♥(50), A♥(51)
    danger_hc = torch.tensor([[0, 2, 5, 7, 14, 17, 19, 26, 29, 36, 49, 50, 51]], dtype=torch.long)
    hc_pair = torch.cat([moon_hc, danger_hc], dim=0)

    is_moon = tp5.is_moon_candidate_hand(hc_pair)
    assert bool(is_moon[0].item()) is True, "Strong hearts+aces moon hand must be flagged as moon candidate"
    assert bool(is_moon[1].item()) is False, "Weak non-moon hand with only 3 high hearts must not be flagged"

    # 2) compute_moon_kit_risk flags bundled moon kits >= 2.0 and safe low/mid dumps == 0.0
    risk = tp5.compute_moon_kit_risk(hc_pair)
    assert risk.shape == (2, 286)
    t_ah_kh_qs = int(pv4.canonical_triple_index_of_cards(danger_hc, torch.tensor([[36, 50, 51]])).item())
    t_ah_kh_qh = int(pv4.canonical_triple_index_of_cards(danger_hc, torch.tensor([[49, 50, 51]])).item())
    t_safe_dump = int(pv4.canonical_triple_index_of_cards(danger_hc, torch.tensor([[5, 7, 19]])).item())
    assert float(risk[1, t_ah_kh_qs].item()) >= 2.0, f"A♥+K♥+Q♠ moon-kit risk too low: {risk[1, t_ah_kh_qs]}"
    assert float(risk[1, t_ah_kh_qh].item()) >= 2.0, f"A♥+K♥+Q♥ moon-kit risk too low: {risk[1, t_ah_kh_qh]}"
    assert float(risk[1, t_safe_dump].item()) == 0.0, f"Safe mid-minor dump should have 0 moon-kit risk"

    # 3) Tactical anchors: Anchor 4 preserves all {Q♥, K♥, A♥} on moon hand; Anchor 5 avoids moon-kit feed on danger hand
    anchors = tp5.compute_tactical_anchor_triples(hc_pair, torch.tensor([0, 0], dtype=torch.long))
    assert anchors.shape == (2, 6)
    triples_tbl = tp5._EnvTables.get(dev).triples
    moon_a4_cards = set(moon_hc[0, triples_tbl[int(anchors[0, 4].item())]].tolist())
    assert moon_a4_cards.isdisjoint({49, 50, 51, 36, 12, 25, 38}), (
        f"Moon-keeper Anchor 4 passed high moon cards: {moon_a4_cards}"
    )
    danger_a5_idx = int(anchors[1, 5].item())
    assert float(risk[1, danger_a5_idx].item()) == 0.0, (
        f"Anti-moon-feed Anchor 5 chose risky pass with risk={float(risk[1, danger_a5_idx].item())}"
    )

    # 4) sample_moon_stratified_deals produces at least the requested moon_deal_frac
    pre_m = tp5.sample_moon_stratified_deals(
        16, dev, rules_id=3, target_score=75, moon_deal_frac=0.25, generator=gen
    )
    hc_m = tp5._hands_seat0_to_cards13(pre_m[:, 0, :])
    n_moon_sampled = int(tp5.is_moon_candidate_hand(hc_m).sum().item())
    assert n_moon_sampled >= 4, f"Expected >=4 stratified moon deals out of 16, got {n_moon_sampled}"

    # 5) select_pass_v5_candidates guarantees inclusion of shipped baseline top-2
    model_scores = torch.zeros((2, 286))
    baseline_scores = torch.full((2, 286), -5.0)
    baseline_scores[:, 17] = 10.0
    baseline_scores[:, 203] = 9.0
    cands = tp5.select_pass_v5_candidates(
        hc_pair,
        model_scores,
        torch.tensor([0, 1], dtype=torch.long),
        k_model=12,
        k_tactical=6,
        k_random=6,
        baseline_scores_286=baseline_scores,
        k_baseline=2,
        explore_eps=0.0,
        generator=gen,
    )
    for b in range(2):
        cand_set = set(cands[b].tolist())
        assert len(cand_set) == 24
        assert 17 in cand_set and 203 in cand_set

    # 6) pass_v5_training_loss upweights moon-active deals when moon_loss_weight > 1.0 with finite gradients
    cfg = pv4.PassV4TeacherConfig(d_model=64, n_heads=1, d_ff=128, n_layers=1, triple_dim=64, pair_rank=8)
    teacher = pv4.PassSetTransformerV4(cfg)
    pre_h, pdir, mscores = deal_hands_gpu(4, dev, rules_id=3, target_score=75, generator=gen)
    t_inp, _, _, _ = pv4.extract_pass_v4_inputs(pre_h, 0, pdir, mscores)
    out = teacher(t_inp)
    cand_idx = torch.arange(8, dtype=torch.long).unsqueeze(0).expand(4, 8)
    tgt_u = torch.full((4, 8), 0.25)
    tgt_u[:, 0] = 0.30
    tgt_om = torch.zeros((4, 8))
    tgt_cm = torch.zeros((4, 8))
    tgt_om[0, 0] = 0.25  # Deal 0 has a large moon swing >= 0.08!
    tgt_cm[1, 1] = 0.20  # Deal 1 has a large conceded-moon swing >= 0.08!
    m1 = pv4.pass_v5_training_loss(
        out, cand_idx, tgt_u, own_moon_target=tgt_om, conc_moon_target=tgt_cm, moon_loss_weight=1.0, moon_event_thresh=0.08
    )
    m25 = pv4.pass_v5_training_loss(
        out, cand_idx, tgt_u, own_moon_target=tgt_om, conc_moon_target=tgt_cm, moon_loss_weight=2.5, moon_event_thresh=0.08
    )
    assert torch.isfinite(m1["total"]) and torch.isfinite(m25["total"])
    assert abs(float(m25["total"].item()) - float(m1["total"].item())) > 1e-6, (
        "moon_loss_weight=2.5 must reweight moon-active deals relative to weight=1.0"
    )
    m25["total"].backward()
    grad_norm = sum(float(p.grad.abs().sum().item()) for p in teacher.parameters() if p.grad is not None)
    assert grad_norm > 0.0

    # 7) rollout_hand_to_end_u01 runs cleanly with frozen INT8 PlayNetGPU (models/play.ihbn) + CRN shared Gumbel
    play_ihbn = Path(__file__).resolve().parent.parent / "models" / "play.ihbn"
    if play_ihbn.is_file():
        gm_play = tp5.frozen_ihbn(play_ihbn.read_bytes(), dev)
        util_table = GPUUtilityTable(Path(__file__).resolve().parent.parent / "src" / "core").to(dev)
        pre_r, pdir_r, ms_r = deal_hands_gpu(4, dev, rules_id=3, target_score=75, generator=gen)
        st_r = apply_passes_gpu(pre_r, pdir_r, heuristic_pass_gpu(pre_r, pdir_r), ms_r, rules_id=3, target_score=75)
        u_mc, om_mc, cm_mc = tp5.rollout_hand_to_end_u01(
            st_r,
            util_table,
            target_score=75,
            rules_id=3,
            play_model=gm_play,
            human_play_model=gm_play,
            use_human_world_mask=torch.tensor([True, True, False, False], dtype=torch.bool),
            n_cands_per_world=2,
            play_temp=0.25,
            human_play_temp=0.70,
            generator=gen,
        )
        assert u_mc.shape == (4,) and om_mc.shape == (4,) and cm_mc.shape == (4,)
        assert torch.isfinite(u_mc).all() and (u_mc >= 0.0).all() and (u_mc <= 1.0).all()

    # 8) run_pass_direction_diagnostics reports moon_hand_keep_top_hearts_rate and moon_kit_feed_rate
    diag = tp5.run_pass_direction_diagnostics(
        teacher, deals_per_dir=12, device=dev, rules_id=3, seed=55, is_student=False
    )
    for d_name in ("Left", "Right", "Across"):
        assert "moon_hand_keep_top_hearts_rate" in diag[d_name]
        assert "moon_kit_feed_rate" in diag[d_name]
        assert 0.0 <= diag[d_name]["moon_hand_keep_top_hearts_rate"] <= 1.0
        assert 0.0 <= diag[d_name]["moon_kit_feed_rate"] <= 1.0


if __name__ == "__main__":
    import math
    t0 = time.perf_counter()
    tests = [
        test_286_triple_lexicographic_and_permutation_parity,
        test_pass_v4_exact_cd_suit_equivariance,
        test_relative_seat_rotation_invariance,
        test_unmasked_sdpa_and_16_token_alignment,
        test_student_warm_start_qat_and_ihbn_parity,
        test_pass_v4_smoke_loss_and_gradients,
        test_parameter_counts_and_sizes,
        test_pass_v5_is_2c_distinguishability,
        test_pass_v5_abs_gap_non_redundancy,
        test_pass_v5_post_pass_delta_features,
        test_pass_v5_trainer_cpu_smoke,
        test_export_v4_ihbn_distill_primitives,
        test_pass_v5_moon_preservation_and_anti_moon_feed,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"All {len(tests)} tests passed in {time.perf_counter() - t0:.2f}s")
