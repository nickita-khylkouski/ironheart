//! Pure-Rust zero-dependency `.ihbn` INT8 inference engine (V5 spec §1.4).
//!
//! Binary container: 32-byte header (`IHBN`, version 1), 32-byte descriptors,
//! payloads each aligned to 16 bytes with zero padding, IEEE CRC-32 over
//! `[32..EOF)`. `op=1` embedding bag (per-column scale/bias, i32 accumulation),
//! `op=2` affine (per-row scale/bias, `bias + dot_i32(qw,qx)*s/127`), CReLU
//! activation quantization `round_ties_even(127*x)`. Output heads stay f32.
//! The same scalar kernels are WASM-compatible (no std-only tricks, no deps).

use crate::ml::obs::{OBS_SCHEMA, RulesId};

pub const IHBN_VERSION: u16 = 1;
pub const IHBN_QUANT: u8 = 1;
pub const MODEL_KIND_BELIEF: u8 = 1;
pub const MODEL_KIND_PLAY: u8 = 2;
pub const MODEL_KIND_PASS: u8 = 3;
pub const OP_EMBED_BAG: u8 = 1;
pub const OP_AFFINE: u8 = 2;
pub const HEADER_LEN: usize = 32;
pub const DESCRIPTOR_LEN: usize = 32;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Descriptor {
    pub id: u16,
    pub op: u8,
    pub rows: usize,
    pub cols: usize,
    pub q_offset: usize,
    pub scale_offset: usize,
    pub bias_offset: usize,
    pub q_len: usize,
    pub scale_len: usize,
    pub bias_len: usize,
}

#[derive(Clone, Debug)]
pub struct IhbnModel {
    data: Vec<u8>,
    pub model_kind: u8,
    pub rules_id: u32,
    pub schema: u32,
    pub arch_id: u32,
    descriptors: Vec<Descriptor>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IhbnError(pub String);
impl std::fmt::Display for IhbnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ihbn: {}", self.0)
    }
}
impl std::error::Error for IhbnError {}
pub type IhbnResult<T> = Result<T, IhbnError>;

fn err<T>(msg: impl Into<String>) -> IhbnResult<T> {
    Err(IhbnError(msg.into()))
}

/// IEEE CRC-32 (reflected polynomial 0xEDB88320), computed bitwise-free via a
/// const-generated table.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    const fn make_table() -> [u32; 256] {
        let mut table = [0u32; 256];
        let mut i = 0usize;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                c = if c & 1 != 0 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
                k += 1;
            }
            table[i] = c;
            i += 1;
        }
        table
    }
    static TABLE: [u32; 256] = make_table();
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc = TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

#[inline]
pub fn round_ties_even(x: f32) -> f32 {
    x.round_ties_even()
}

/// Quantize a CReLU activation in [0,1] to an INT8 code in [-127,127].
#[inline]
pub fn quantize_activation(x: f32) -> i32 {
    (round_ties_even(127.0 * x).clamp(-127.0, 127.0)) as i32
}

#[inline]
pub fn crelu(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

fn ru16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn ru32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn rf32(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// Alias for [`IhbnModel`].
pub type Model = IhbnModel;

impl IhbnModel {
    /// Alias for [`Self::load`].
    pub fn from_bytes(bytes: &[u8]) -> IhbnResult<Self> {
        Self::load(bytes)
    }
    /// Alias for [`Self::load`].
    pub fn parse(bytes: &[u8]) -> IhbnResult<Self> {
        Self::load(bytes)
    }
    /// Alias for [`Self::load`] (canonical Wave 2 name, mirrors
    /// `PlayPolicyValueNet::from_ihbn_bytes` / `PassRankerNet::from_ihbn_bytes`).
    pub fn from_ihbn_bytes(bytes: &[u8]) -> IhbnResult<Self> {
        Self::load(bytes)
    }
    /// Parse and validate a container. Rejects bad magic/version/kind/quant,
    /// schema mismatch, arch mismatch, descriptor/payload bound violations,
    /// overlapping payloads, non-zero padding, non-finite biases and
    /// non-positive/non-finite scales, and CRC mismatch.
    pub fn load(bytes: &[u8]) -> IhbnResult<Self> {
        Self::load_impl(bytes, None)
    }
    /// Like [`Self::load`] but additionally rejects a rules-ID mismatch.
    pub fn load_for(bytes: &[u8], expected_rules: RulesId) -> IhbnResult<Self> {
        Self::load_impl(bytes, Some(expected_rules.as_u32()))
    }
    fn load_impl(bytes: &[u8], expected_rules: Option<u32>) -> IhbnResult<Self> {
        if bytes.len() < HEADER_LEN {
            return err("file shorter than 32-byte header");
        }
        if &bytes[0..4] != b"IHBN" {
            return err("bad magic");
        }
        let version = ru16(bytes, 4);
        if version != IHBN_VERSION {
            return err(format!("unsupported version {version}"));
        }
        let model_kind = bytes[6];
        let quant = bytes[7];
        if !(1..=3).contains(&model_kind) {
            return err(format!("invalid model_kind {model_kind}"));
        }
        if quant != IHBN_QUANT {
            return err(format!("unsupported quantization {quant}"));
        }
        let schema = ru32(bytes, 8);
        if schema != OBS_SCHEMA {
            return err(format!(
                "schema mismatch: {schema:#010x} != {OBS_SCHEMA:#010x}"
            ));
        }
        let rules_id = ru32(bytes, 12);
        if let Some(exp) = expected_rules {
            if rules_id != exp {
                return err(format!("rules-id mismatch: {rules_id} != {exp}"));
            }
        }
        let arch_id = ru32(bytes, 16);
        let expected_arch = 0x0001_0000u32 + model_kind as u32;
        if arch_id != expected_arch {
            return err(format!(
                "arch-id mismatch: {arch_id:#x} != {expected_arch:#x}"
            ));
        }
        let desc_count = ru32(bytes, 20) as usize;
        let file_len = ru32(bytes, 24) as usize;
        let crc_stored = ru32(bytes, 28);
        if file_len != bytes.len() {
            return err(format!(
                "file length field {file_len} != actual {}",
                bytes.len()
            ));
        }
        if desc_count == 0 || desc_count > 4096 {
            return err(format!("implausible descriptor count {desc_count}"));
        }
        let header_end = HEADER_LEN
            .checked_add(
                desc_count
                    .checked_mul(DESCRIPTOR_LEN)
                    .ok_or_else(|| IhbnError("desc count overflow".into()))?,
            )
            .ok_or_else(|| IhbnError("header overflow".into()))?;
        if header_end > bytes.len() {
            return err("descriptor table overruns file");
        }
        // CRC over [32..EOF).
        let crc_actual = crc32_ieee(&bytes[HEADER_LEN..]);
        if crc_actual != crc_stored {
            return err(format!(
                "CRC mismatch: stored {crc_stored:#010x} actual {crc_actual:#010x}"
            ));
        }
        let mut descriptors: Vec<Descriptor> = Vec::with_capacity(desc_count);
        // Payload intervals for overlap checks (including header as blocked).
        let mut intervals: Vec<(usize, usize)> = vec![(0, header_end)];
        for i in 0..desc_count {
            let o = HEADER_LEN + i * DESCRIPTOR_LEN;
            let id = ru16(bytes, o);
            let op = bytes[o + 2];
            let reserved_a = bytes[o + 3];
            let rows = ru32(bytes, o + 4) as usize;
            let cols = ru32(bytes, o + 8) as usize;
            let q_offset = ru32(bytes, o + 12) as usize;
            let scale_offset = ru32(bytes, o + 16) as usize;
            let bias_offset = ru32(bytes, o + 20) as usize;
            let q_len = ru32(bytes, o + 24) as usize;
            let reserved_b = ru32(bytes, o + 28);
            if id as usize != i {
                return err(format!("descriptor id {id} != position {i}"));
            }
            if reserved_a != 0 || reserved_b != 0 {
                return err("descriptor reserved fields must be zero");
            }
            if op != OP_EMBED_BAG && op != OP_AFFINE {
                return err(format!("unsupported op {op}"));
            }
            if rows == 0 || cols == 0 || rows > 20_000_000 || cols > 20_000_000 {
                return err("implausible descriptor shape");
            }
            let expect_q = rows
                .checked_mul(cols)
                .ok_or_else(|| IhbnError("shape overflow".into()))?;
            if q_len != expect_q {
                return err(format!("q_len {q_len} != rows*cols {expect_q}"));
            }
            let vec_len_elems = match op {
                OP_EMBED_BAG => cols,
                _ => rows,
            };
            let expect_sb = vec_len_elems
                .checked_mul(4)
                .ok_or_else(|| IhbnError("shape overflow".into()))?;
            for (name, off, len) in [
                ("q", q_offset, q_len),
                ("scale", scale_offset, expect_sb),
                ("bias", bias_offset, expect_sb),
            ] {
                if off % 16 != 0 {
                    return err(format!(
                        "descriptor {i} {name} offset {off} not 16-byte aligned"
                    ));
                }
                let end = off
                    .checked_add(len)
                    .ok_or_else(|| IhbnError("payload overflow".into()))?;
                if end > bytes.len() {
                    return err(format!("descriptor {i} {name} payload overruns file"));
                }
                intervals.push((off, end));
            }
            // Validate scales/biases are finite (scales positive).
            for k in 0..vec_len_elems {
                let s = rf32(bytes, scale_offset + k * 4);
                if !s.is_finite() || s <= 0.0 {
                    return err(format!("descriptor {i} scale[{k}]={s} not positive finite"));
                }
                let b = rf32(bytes, bias_offset + k * 4);
                if !b.is_finite() {
                    return err(format!("descriptor {i} bias[{k}]={b} not finite"));
                }
            }
            descriptors.push(Descriptor {
                id,
                op,
                rows,
                cols,
                q_offset,
                scale_offset,
                bias_offset,
                q_len,
                scale_len: expect_sb,
                bias_len: expect_sb,
            });
        }
        // Non-overlapping payload bounds.
        intervals.sort_unstable();
        for w in intervals.windows(2) {
            if w[1].0 < w[0].1 {
                return err(format!("overlapping payloads: {:?} vs {:?}", w[0], w[1]));
            }
        }
        // Zero padding in every gap between header end / payload intervals and EOF.
        let mut cursor = header_end;
        for &(start, end) in intervals.iter().skip(1) {
            if start > cursor && bytes[cursor..start].iter().any(|&b| b != 0) {
                return err("non-zero alignment padding");
            }
            cursor = cursor.max(end);
        }
        if cursor < bytes.len() && bytes[cursor..].iter().any(|&b| b != 0) {
            return err("non-zero trailing padding");
        }
        Ok(Self {
            data: bytes.to_vec(),
            model_kind,
            rules_id,
            schema,
            arch_id,
            descriptors,
        })
    }

    pub fn descriptors(&self) -> &[Descriptor] {
        &self.descriptors
    }
    pub fn descriptor(&self, id: usize) -> IhbnResult<&Descriptor> {
        self.descriptors
            .get(id)
            .ok_or_else(|| IhbnError(format!("no descriptor {id}")))
    }
    fn scale(&self, d: &Descriptor, k: usize) -> f32 {
        rf32(&self.data, d.scale_offset + k * 4)
    }
    fn bias(&self, d: &Descriptor, k: usize) -> f32 {
        rf32(&self.data, d.bias_offset + k * 4)
    }
    #[inline]
    fn q(&self, d: &Descriptor, idx: usize) -> i32 {
        self.data[d.q_offset + idx] as i8 as i32
    }

    /// i32 sparse embedding-bag accumulator for one op=1 descriptor.
    pub fn embedding_bag_accum(&self, desc_id: usize, indices: &[usize]) -> IhbnResult<Vec<i32>> {
        let d = self.descriptor(desc_id)?.clone();
        if d.op != OP_EMBED_BAG {
            return err("descriptor is not an embedding bag");
        }
        let mut acc = vec![0i32; d.cols];
        self.embedding_bag_accum_into(&d, indices, &mut acc)?;
        Ok(acc)
    }
    fn embedding_bag_accum_into(
        &self,
        d: &Descriptor,
        indices: &[usize],
        acc: &mut [i32],
    ) -> IhbnResult<()> {
        for &row in indices {
            if row >= d.rows {
                return err(format!("bag row {row} >= rows {}", d.rows));
            }
            let base = row * d.cols;
            for c in 0..d.cols {
                acc[c] += self.q(d, base + c);
            }
        }
        Ok(())
    }
    /// Embedding bag + column scale + column bias + CReLU.
    pub fn embedding_bag(&self, desc_id: usize, indices: &[usize]) -> IhbnResult<Vec<f32>> {
        let d = self.descriptor(desc_id)?.clone();
        let acc = self.embedding_bag_accum(desc_id, indices)?;
        Ok((0..d.cols)
            .map(|c| crelu(self.bias(&d, c) + acc[c] as f32 * self.scale(&d, c)))
            .collect())
    }
    /// dot_i32(qw[row], qx) for one affine row — the exact integer kernel.
    pub fn affine_dot_i32(&self, desc_id: usize, row: usize, qx: &[i32]) -> IhbnResult<i64> {
        let d = self.descriptor(desc_id)?.clone();
        if d.op != OP_AFFINE {
            return err("descriptor is not affine");
        }
        if row >= d.rows || qx.len() != d.cols {
            return err("affine shape mismatch");
        }
        let mut acc: i64 = 0;
        let base = row * d.cols;
        for k in 0..d.cols {
            acc += (self.q(&d, base + k) as i64) * (qx[k] as i64);
        }
        Ok(acc)
    }
    /// Affine `bias[row] + dot_i32(qw,qx)*s/127` for all rows (input is
    /// quantized internally with `round_ties_even(127*x)`).
    pub fn affine(&self, desc_id: usize, input: &[f32]) -> IhbnResult<Vec<f32>> {
        let d = self.descriptor(desc_id)?.clone();
        if d.op != OP_AFFINE {
            return err("descriptor is not affine");
        }
        if input.len() != d.cols {
            return err("affine input width mismatch");
        }
        let qx: Vec<i32> = input.iter().map(|&x| quantize_activation(x)).collect();
        self.affine_q(&d, &qx)
    }
    fn affine_q(&self, d: &Descriptor, qx: &[i32]) -> IhbnResult<Vec<f32>> {
        let mut out = Vec::with_capacity(d.rows);
        for row in 0..d.rows {
            let dot = self.affine_dot_i32(d.id as usize, row, qx)?;
            out.push(self.bias(d, row) + dot as f32 * self.scale(d, row) / 127.0);
        }
        Ok(out)
    }
    pub fn affine_crelu(&self, desc_id: usize, input: &[f32]) -> IhbnResult<Vec<f32>> {
        Ok(self
            .affine(desc_id, input)?
            .into_iter()
            .map(crelu)
            .collect())
    }
    /// Gathered-row affine (pass pair head): computes only the listed rows.
    pub fn affine_gather_rows(
        &self,
        desc_id: usize,
        input: &[f32],
        rows: &[usize],
    ) -> IhbnResult<Vec<f32>> {
        let d = self.descriptor(desc_id)?.clone();
        if d.op != OP_AFFINE {
            return err("descriptor is not affine");
        }
        if input.len() != d.cols {
            return err("affine input width mismatch");
        }
        let qx: Vec<i32> = input.iter().map(|&x| quantize_activation(x)).collect();
        let mut out = Vec::with_capacity(rows.len());
        for &row in rows {
            let dot = self.affine_dot_i32(desc_id, row, &qx)?;
            out.push(self.bias(&d, row) + dot as f32 * self.scale(&d, row) / 127.0);
        }
        Ok(out)
    }

    /// Belief forward: `bag[64]→CReLU→(64,192)→CReLU→(192,128)→CReLU→(128,156)→[52,3]`.
    /// Returns the 156 finite f32 log-potentials (output head stays f32).
    pub fn belief_logits(&self, indices: &[usize]) -> IhbnResult<Vec<f32>> {
        Ok(self.belief_forward(indices)?.logits)
    }
    pub fn belief_forward(&self, indices: &[usize]) -> IhbnResult<BeliefForward> {
        if self.model_kind != MODEL_KIND_BELIEF {
            return err("model is not a belief model");
        }
        let shapes = [(64usize, 1u8), (192, 2), (128, 2), (156, 2)];
        // bag: rows any, cols 64 / linear1 192x64 / linear2 128x192 / owner 156x128
        let bag = self.descriptor(0)?.clone();
        if bag.op != OP_EMBED_BAG || bag.cols != 64 {
            return err("belief bag descriptor shape mismatch");
        }
        let l1 = self.descriptor(1)?.clone();
        let l2 = self.descriptor(2)?.clone();
        let head = self.descriptor(3)?.clone();
        if l1.op != OP_AFFINE || l1.rows != 192 || l1.cols != 64 {
            return err("belief linear1 shape mismatch");
        }
        if l2.op != OP_AFFINE || l2.rows != 128 || l2.cols != 192 {
            return err("belief linear2 shape mismatch");
        }
        if head.op != OP_AFFINE || head.rows != 156 || head.cols != 128 {
            return err("belief owner shape mismatch");
        }
        let _ = shapes;
        let bag_accum = self.embedding_bag_accum(0, indices)?;
        let bag_act: Vec<f32> = (0..64)
            .map(|c| crelu(self.bias(&bag, c) + bag_accum[c] as f32 * self.scale(&bag, c)))
            .collect();
        let q1: Vec<i32> = bag_act.iter().map(|&x| quantize_activation(x)).collect();
        let h1_raw = self.affine_q(&l1, &q1)?;
        let h1: Vec<f32> = h1_raw.iter().map(|&x| crelu(x)).collect();
        let q2: Vec<i32> = h1.iter().map(|&x| quantize_activation(x)).collect();
        let h2_raw = self.affine_q(&l2, &q2)?;
        let h2: Vec<f32> = h2_raw.iter().map(|&x| crelu(x)).collect();
        let q3: Vec<i32> = h2.iter().map(|&x| quantize_activation(x)).collect();
        let logits = self.affine_q(&head, &q3)?;
        if logits.iter().any(|x| !x.is_finite()) {
            return err("non-finite belief logits");
        }
        Ok(BeliefForward {
            bag_accum,
            bag_activation: bag_act,
            q_bag: q1,
            h1_raw,
            h1,
            q_h1: q2,
            h2_raw,
            h2,
            q_h2: q3,
            logits,
        })
    }
}

#[derive(Clone, Debug)]
pub struct BeliefForward {
    pub bag_accum: Vec<i32>,
    pub bag_activation: Vec<f32>,
    pub q_bag: Vec<i32>,
    pub h1_raw: Vec<f32>,
    pub h1: Vec<f32>,
    pub q_h1: Vec<i32>,
    pub h2_raw: Vec<f32>,
    pub h2: Vec<f32>,
    pub q_h2: Vec<i32>,
    pub logits: Vec<f32>,
}

/// Per-channel quantization helpers mirroring the Python exporter:
/// `s = max(abs(W))/127`, `q = round_ties_even(W/s)` clamped to `[-127,127]`;
/// an all-zero channel uses `s = 1`.
pub fn quantize_channel(values: &[f32]) -> (Vec<i8>, f32) {
    let max_abs = values.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
    let s = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
    let q = values
        .iter()
        .map(|&x| (round_ties_even(x / s).clamp(-127.0, 127.0)) as i8)
        .collect();
    (q, s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_tiny() -> Vec<u8> {
        // Hand-build a minimal valid belief-kind container with 1 descriptor
        // (embedding bag 4 rows x 2 cols) using our own layout rules.
        let mut desc = Vec::new();
        // payloads: q 8 bytes, scale 2*4, bias 2*4, each 16-aligned.
        // header 32 + desc 32 = 64, already aligned.
        let q_off = 64usize;
        let s_off = 80usize; // 64+8=72 -> align 80
        let b_off = 96usize; // 80+8=88 -> align 96
        let total = 112usize; // 96+8=104 -> pad to file len 112? keep 104
        let total = 104usize;
        let _ = total;
        desc.extend_from_slice(&0u16.to_le_bytes());
        desc.push(OP_EMBED_BAG);
        desc.push(0);
        desc.extend_from_slice(&4u32.to_le_bytes());
        desc.extend_from_slice(&2u32.to_le_bytes());
        desc.extend_from_slice(&(q_off as u32).to_le_bytes());
        desc.extend_from_slice(&(s_off as u32).to_le_bytes());
        desc.extend_from_slice(&(b_off as u32).to_le_bytes());
        desc.extend_from_slice(&8u32.to_le_bytes());
        desc.extend_from_slice(&0u32.to_le_bytes());
        let mut file = vec![0u8; total];
        file[0..4].copy_from_slice(b"IHBN");
        file[4..6].copy_from_slice(&1u16.to_le_bytes());
        file[6] = MODEL_KIND_BELIEF;
        file[7] = IHBN_QUANT;
        file[8..12].copy_from_slice(&OBS_SCHEMA.to_le_bytes());
        file[12..16].copy_from_slice(&1u32.to_le_bytes());
        file[16..20].copy_from_slice(&(0x0001_0001u32).to_le_bytes());
        file[20..24].copy_from_slice(&1u32.to_le_bytes());
        file[24..28].copy_from_slice(&(total as u32).to_le_bytes());
        file[32..64].copy_from_slice(&desc);
        file[q_off..q_off + 8].copy_from_slice(&[1u8, 255, 2, 254, 3, 253, 4, 252]);
        file[s_off..s_off + 4].copy_from_slice(&0.5f32.to_le_bytes());
        file[s_off + 4..s_off + 8].copy_from_slice(&0.25f32.to_le_bytes());
        file[b_off..b_off + 4].copy_from_slice(&0.1f32.to_le_bytes());
        file[b_off + 4..b_off + 8].copy_from_slice(&(-0.1f32).to_le_bytes());
        let crc = crc32_ieee(&file[32..]);
        file[28..32].copy_from_slice(&crc.to_le_bytes());
        file
    }

    #[test]
    fn crc_known_vector() {
        // IEEE CRC-32 of "123456789" is 0xCBF43926.
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_ieee(b""), 0);
    }

    #[test]
    fn load_and_bag_kernel() {
        let file = build_tiny();
        let m = IhbnModel::load(&file).unwrap();
        assert_eq!(m.model_kind, MODEL_KIND_BELIEF);
        let acc = m.embedding_bag_accum(0, &[0, 1]).unwrap();
        assert_eq!(acc, vec![3, -3]);
        let act = m.embedding_bag(0, &[0, 1]).unwrap();
        // CReLU(0.1 + 3*0.5) = CReLU(1.6) = 1, CReLU(-0.1 - 3*0.25) = 0.
        assert!((act[0] - 1.0).abs() < 1e-6);
        assert!((act[1] - 0.0).abs() < 1e-6);
        assert_eq!(quantize_activation(1.0), 127);
        assert_eq!(quantize_activation(0.0), 0);
        // 127*0.5 = 63.5 -> ties to even 64.
        assert_eq!(quantize_activation(0.5), 64);
    }

    #[test]
    fn rejection_tests() {
        let file = build_tiny();
        // Truncation (file-len mismatch).
        assert!(IhbnModel::load(&file[..50]).is_err());
        // Bad CRC: flip a payload byte.
        let mut bad = file.clone();
        bad[70] ^= 0xFF;
        assert!(IhbnModel::load(&bad).is_err());
        // Rules mismatch.
        assert!(IhbnModel::load_for(&file, RulesId::PlayOk75Pairwise).is_err());
        assert!(IhbnModel::load_for(&file, RulesId::CardGamesIo100).is_ok());
        // Schema mismatch (header field is outside CRC range, so CRC still passes).
        let mut bad_schema = file.clone();
        bad_schema[8] = 0xFF;
        assert!(IhbnModel::load(&bad_schema).is_err());
        // Bad magic.
        let mut bad_magic = file.clone();
        bad_magic[0] = b'X';
        assert!(IhbnModel::load(&bad_magic).is_err());
        // Non-positive scale: rewrite scale 0 and fix CRC.
        let mut bad_scale = file.clone();
        bad_scale[80..84].copy_from_slice(&0.0f32.to_le_bytes());
        let crc = crc32_ieee(&bad_scale[32..]);
        bad_scale[28..32].copy_from_slice(&crc.to_le_bytes());
        assert!(IhbnModel::load(&bad_scale).is_err());
    }
}
