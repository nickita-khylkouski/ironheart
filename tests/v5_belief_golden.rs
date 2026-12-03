//! Shared golden parity test (§6): Rust vs Python byte-exact observation
//! fields and <= 2e-4 max abs logit diff on `tests/fixtures/v5_belief_golden.*`.

use ironheart::ml::{CanonicalObs, IhbnModel, RulesId, sparse_indices_pass, sparse_indices_play};
use serde_json::Value;
use std::path::PathBuf;

fn fixture() -> Value {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v5_belief_golden.json");
    let text = std::fs::read_to_string(p).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

#[test]
fn golden_byte_exact_and_logit_parity() {
    let fx = fixture();
    assert_eq!(fx["schema"].as_u64().unwrap(), 0x0005_0001);
    let rules = RulesId::from_u32(fx["rules_id"].as_u64().unwrap() as u32).unwrap();
    let rec_hex = fx["record_hex"].as_str().unwrap();
    let rec_bytes = hex_bytes(rec_hex);
    let rec: [u8; 128] = rec_bytes.as_slice().try_into().unwrap();
    let obs = CanonicalObs::from_record_128(&rec, rules).unwrap();

    // Byte-exact canonical fields vs Python.
    let canon = &fx["canonical"];
    for c in 0..52 {
        for k in 0..7 {
            assert_eq!(
                obs.cards[c][k] as u64,
                canon["cards"][c][k].as_u64().unwrap(),
                "card {c} col {k}"
            );
        }
    }
    for g in 0..54 {
        assert_eq!(
            obs.globals[g] as u64,
            canon["globals"][g].as_u64().unwrap(),
            "global {g}"
        );
    }
    // Sparse indices byte-exact (play + pass).
    let mut idx = Vec::new();
    sparse_indices_play(&obs, &mut idx);
    let expected: Vec<usize> = fx["sparse_indices_play"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    assert_eq!(idx, expected);
    let mut pidx = Vec::new();
    sparse_indices_pass(&obs, &mut pidx);
    let expected_pass: Vec<usize> = fx["sparse_indices_pass"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    assert_eq!(pidx, expected_pass);

    // All four rotations decode to the same relative canonical.
    for rot in fx["rotations"].as_array().unwrap() {
        let rb = hex_bytes(rot["record_hex"].as_str().unwrap());
        let r: [u8; 128] = rb.as_slice().try_into().unwrap();
        let robs = CanonicalObs::from_record_128(&r, rules).unwrap();
        assert_eq!(robs, obs, "rotation {}", rot["rotation"]);
    }

    // Weights: load the deterministic .ihbn and compare integer-reference
    // intermediates + logits vs Python.
    let wpath = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(fx["weights_file"].as_str().unwrap());
    let wbytes = std::fs::read(wpath).unwrap();
    let model = IhbnModel::load_for(&wbytes, rules).unwrap();
    let fwd = model.belief_forward(&idx).unwrap();
    let inter = &fx["intermediates"];
    let exp_acc: Vec<i64> = inter["bag_accum"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    let got_acc: Vec<i64> = fwd.bag_accum.iter().map(|&x| x as i64).collect();
    assert_eq!(got_acc, exp_acc, "bag accumulator mismatch");
    let exp_logits: Vec<f64> = inter["logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(fwd.logits.len(), exp_logits.len());
    let max_diff = fwd
        .logits
        .iter()
        .zip(exp_logits.iter())
        .map(|(a, b)| (*a as f64 - b).abs())
        .fold(0.0f64, f64::max);
    assert!(max_diff <= 2e-4, "max logit diff {max_diff} > 2e-4");

    // Wrong rules must be rejected on the golden weights.
    let other = match rules {
        RulesId::CardGamesIo100 => RulesId::PlayOk75Pairwise,
        RulesId::PlayOk75Pairwise => RulesId::CardGamesIo100,
    };
    assert!(IhbnModel::load_for(&wbytes, other).is_err());
    // Truncation + CRC corruption must be rejected.
    assert!(IhbnModel::load(&wbytes[..wbytes.len() - 16]).is_err());
    let mut bad = wbytes.clone();
    let n = bad.len();
    bad[n - 8] ^= 0xFF;
    assert!(IhbnModel::load(&bad).is_err());
}
