//! Pure-Rust zero-dependency `.ihbn` INT8 inference engine (V5 spec §1.4).
//!
//! Binary container: 32-byte header (`IHBN`, version 1), 32-byte descriptors,
//! payloads each aligned to 16 bytes with zero padding, IEEE CRC-32 over
//! `[32..EOF)`. `op=1` embedding bag (per-column scale/bias, i32 accumulation),
//! `op=2` affine (per-row scale/bias, `bias + dot_i32(qw,qx)*s/127`), CReLU
//! activation quantization `round_ties_even(127*x)`. Output heads stay f32.
//! Integer kernels dispatch to NEON or WASM SIMD128 when available at compile time.

use crate::ml::obs::{ModelRules, OBS_SCHEMA};

pub const IHBN_VERSION: u16 = 1;
pub const IHBN_QUANT: u8 = 1;
pub const MODEL_KIND_BELIEF: u8 = 1;
pub const MODEL_KIND_PLAY: u8 = 2;
pub const MODEL_KIND_PASS: u8 = 3;
pub const MODEL_KIND_PLAY_TRANSFORMER: u8 = 4;
pub const ARCH_ID_PLAY_V1: u32 = 0x0001_0002;
pub const ARCH_ID_PLAY_V2: u32 = 0x0001_0003;
pub const ARCH_ID_PLAY_V3: u32 = 0x0001_0004;
pub const ARCH_ID_PLAY_V4: u32 = 0x0001_0005;
pub const ARCH_ID_PLAY_V4_TRANSFORMER: u32 = 0x0001_0006;
pub const ARCH_ID_PLAY_V4C_AXIAL: u32 = 0x0001_0007;
pub const ARCH_ID_PASS_V3: u32 = 0x0001_0003;
pub const ARCH_ID_PASS_V4: u32 = 0x0001_0013;
pub const OP_EMBED_BAG: u8 = 1;
pub const OP_AFFINE: u8 = 2;
pub const OP_RMSNORM: u8 = 3;
pub const OP_META_U32: u8 = 4;
pub const OP_F32_TENSOR: u8 = 5;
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

fn quantize_input(input: &[f32]) -> Vec<i8> {
    input
        .iter()
        .map(|&x| quantize_activation(x) as i8)
        .collect()
}

/// Scalar reference dot product of equal-length signed byte slices.
/// Sums outside the `i32` range wrap.
#[inline]
pub fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0i32, |sum, (&a, &b)| {
        sum.wrapping_add(i32::from(a) * i32::from(b))
    })
}

/// Scalar reference accumulation of one signed byte row into equal-length lanes.
/// Sums outside the `i32` range wrap.
#[inline]
pub fn bag_sum_scalar(acc: &mut [i32], row: &[i8]) {
    assert_eq!(acc.len(), row.len());
    for (acc, &q) in acc.iter_mut().zip(row) {
        *acc = acc.wrapping_add(i32::from(q));
    }
}

/// Dot product with the same semantics as [`dot_i8_scalar`].
#[inline]
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    {
        assert_eq!(a.len(), b.len());
        simd::dot(a, b)
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    dot_i8_scalar(a, b)
}

/// Fast dot product when every element of `b` is non-negative (`0..=127`, e.g. CReLU).
/// Bit-exact with [`dot_i8_scalar`].
#[inline]
pub fn dot_i8_nonneg_rhs(a: &[i8], b: &[i8]) -> i32 {
    debug_assert!(b.iter().all(|&v| v >= 0));
    #[cfg(target_arch = "x86_64")]
    {
        assert_eq!(a.len(), b.len());
        simd::dot_nonneg_rhs(a, b)
    }
    #[cfg(not(target_arch = "x86_64"))]
    dot_i8(a, b)
}

/// 4-row register-blocked dot product against shared `b`. Bit-exact with [`dot_i8_scalar`].
#[inline]
pub fn dot4_i8(w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8], b: &[i8]) -> [i32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        assert_eq!(w0.len(), b.len());
        assert_eq!(w1.len(), b.len());
        assert_eq!(w2.len(), b.len());
        assert_eq!(w3.len(), b.len());
        simd::dot4(w0, w1, w2, w3, b)
    }
    #[cfg(not(target_arch = "aarch64"))]
    [
        dot_i8(w0, b),
        dot_i8(w1, b),
        dot_i8(w2, b),
        dot_i8(w3, b),
    ]
}

/// 4-row register-blocked dot product against shared non-negative `b` (`0..=127`).
/// Bit-exact with [`dot_i8_scalar`].
#[inline]
pub fn dot4_i8_nonneg_rhs(w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8], b: &[i8]) -> [i32; 4] {
    debug_assert!(b.iter().all(|&v| v >= 0));
    #[cfg(target_arch = "x86_64")]
    {
        assert_eq!(w0.len(), b.len());
        assert_eq!(w1.len(), b.len());
        assert_eq!(w2.len(), b.len());
        assert_eq!(w3.len(), b.len());
        simd::dot4_nonneg_rhs(w0, w1, w2, w3, b)
    }
    #[cfg(not(target_arch = "x86_64"))]
    dot4_i8(w0, w1, w2, w3, b)
}

/// Fast signed INT8 dot product when `b` elements are clamped to `-127..=127`
/// (true for all dynamic per-token quantized activations in IHBN v4).
/// `a` may take ANY `i8` value in `-128..=127`. Bit-exact with [`dot_i8_scalar`].
#[inline]
pub fn dot_i8_signed_rhs127(a: &[i8], b: &[i8]) -> i32 {
    debug_assert!(b.iter().all(|&v| v >= -127));
    #[cfg(target_arch = "x86_64")]
    {
        assert_eq!(a.len(), b.len());
        simd::dot_signed_rhs127(a, b)
    }
    #[cfg(not(target_arch = "x86_64"))]
    dot_i8(a, b)
}

/// 4-row register-blocked signed INT8 dot product against shared `b` in `-127..=127`.
/// `w0..w3` may take ANY `i8` value in `-128..=127`. Bit-exact with [`dot_i8_scalar`].
#[inline]
pub fn dot4_i8_signed_rhs127(w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8], b: &[i8]) -> [i32; 4] {
    debug_assert!(b.iter().all(|&v| v >= -127));
    #[cfg(target_arch = "x86_64")]
    {
        assert_eq!(w0.len(), b.len());
        assert_eq!(w1.len(), b.len());
        assert_eq!(w2.len(), b.len());
        assert_eq!(w3.len(), b.len());
        simd::dot4_signed_rhs127(w0, w1, w2, w3, b)
    }
    #[cfg(not(target_arch = "x86_64"))]
    dot4_i8(w0, w1, w2, w3, b)
}

/// 4-row W × 2-token X register-blocked INT8 GEMM microkernel (`x0, x1` in `-127..=127`).
/// Returns `out[row][tok]` bit-exact with [`dot_i8_scalar`].
#[inline]
pub fn dot4x2_i8_signed_rhs127(
    w0: &[i8],
    w1: &[i8],
    w2: &[i8],
    w3: &[i8],
    x0: &[i8],
    x1: &[i8],
) -> [[i32; 2]; 4] {
    debug_assert!(x0.iter().all(|&v| v >= -127) && x1.iter().all(|&v| v >= -127));
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let n = x0.len();
        assert_eq!(x1.len(), n);
        assert_eq!(w0.len(), n);
        assert_eq!(w1.len(), n);
        assert_eq!(w2.len(), n);
        assert_eq!(w3.len(), n);
        simd::dot4x2_signed_rhs127(w0, w1, w2, w3, x0, x1)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let c0 = dot4_i8_signed_rhs127(w0, w1, w2, w3, x0);
        let c1 = dot4_i8_signed_rhs127(w0, w1, w2, w3, x1);
        [
            [c0[0], c1[0]],
            [c0[1], c1[1]],
            [c0[2], c1[2]],
            [c0[3], c1[3]],
        ]
    }
}

/// Returns true when the current CPU supports a dedicated 4×4 INT8 GEMM microkernel
/// (ARM64 NEON `sdot`, or x86_64 AVX-512 VNNI `vpdpbusd` with 32 ZMM registers).
#[inline]
pub fn has_fast_dot4x4_i8() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(target_arch = "x86_64")]
    {
        simd::has_avx512vnni()
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        false
    }
}

/// Returns true when the current CPU supports a dedicated 8×8 INT8 matrix microkernel
/// (ARMv8.6-A `i8mm` `smmla` on Apple M2+/M5 and Graviton3+).
#[inline]
pub fn has_fast_dot8x8_i8() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        simd::has_i8mm()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// 4-row W × 4-token X register-blocked INT8 GEMM microkernel (`x0..x3` in `-127..=127`).
/// Uses 16 accumulators natively on ARM64 NEON `sdot` (32 vector regs) and x86_64 AVX-512 VNNI
/// `vpdpbusd` (32 ZMM regs, 64 MACs/inst), falling back to 2× `dot4x2` on AVX2.
/// Returns `out[row][tok]` bit-exact with [`dot_i8_scalar`].
#[inline]
pub fn dot4x4_i8_signed_rhs127(
    w0: &[i8],
    w1: &[i8],
    w2: &[i8],
    w3: &[i8],
    x0: &[i8],
    x1: &[i8],
    x2: &[i8],
    x3: &[i8],
) -> [[i32; 4]; 4] {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    {
        let n = x0.len();
        assert_eq!(x1.len(), n);
        assert_eq!(x2.len(), n);
        assert_eq!(x3.len(), n);
        assert_eq!(w0.len(), n);
        assert_eq!(w1.len(), n);
        assert_eq!(w2.len(), n);
        assert_eq!(w3.len(), n);
        simd::dot4x4_signed_rhs127(w0, w1, w2, w3, x0, x1, x2, x3)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let a = dot4x2_i8_signed_rhs127(w0, w1, w2, w3, x0, x1);
        let b = dot4x2_i8_signed_rhs127(w0, w1, w2, w3, x2, x3);
        [
            [a[0][0], a[0][1], b[0][0], b[0][1]],
            [a[1][0], a[1][1], b[1][0], b[1][1]],
            [a[2][0], a[2][1], b[2][0], b[2][1]],
            [a[3][0], a[3][1], b[3][0], b[3][1]],
        ]
    }
}

/// 8-row W × 8-token X register-blocked INT8 GEMM microkernel (`x[0..8]` in `-127..=127`).
/// On ARM64 with `FEAT_I8MM` (`smmla`), computes 1024 INT8 MACs per 16-byte K step in 28/32
/// NEON registers with zero horizontal reduction overhead. Falls back to 4× `dot4x4` elsewhere.
/// Returns `out[row][tok]` bit-exact with [`dot_i8_scalar`].
#[inline]
pub fn dot8x8_i8_signed_rhs127(w: [&[i8]; 8], x: [&[i8]; 8]) -> [[i32; 8]; 8] {
    #[cfg(target_arch = "aarch64")]
    {
        let n = x[0].len();
        for i in 1..8 {
            assert_eq!(x[i].len(), n);
        }
        for i in 0..8 {
            assert_eq!(w[i].len(), n);
        }
        simd::dot8x8_signed_rhs127(w, x)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let a = dot4x4_i8_signed_rhs127(w[0], w[1], w[2], w[3], x[0], x[1], x[2], x[3]);
        let b = dot4x4_i8_signed_rhs127(w[0], w[1], w[2], w[3], x[4], x[5], x[6], x[7]);
        let c = dot4x4_i8_signed_rhs127(w[4], w[5], w[6], w[7], x[0], x[1], x[2], x[3]);
        let d = dot4x4_i8_signed_rhs127(w[4], w[5], w[6], w[7], x[4], x[5], x[6], x[7]);
        let mut out = [[0i32; 8]; 8];
        for r in 0..4 {
            for t in 0..4 {
                out[r][t] = a[r][t];
                out[r][t + 4] = b[r][t];
                out[r + 4][t] = c[r][t];
                out[r + 4][t + 4] = d[r][t];
            }
        }
        out
    }
}

/// Add a row with the same semantics as [`bag_sum_scalar`].
#[inline]
pub fn bag_accumulate_i32(acc: &mut [i32], row: &[i8]) {
    #[cfg(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    {
        assert_eq!(acc.len(), row.len());
        simd::bag(acc, row);
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    bag_sum_scalar(acc, row);
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use super::{bag_sum_scalar, dot_i8_scalar};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn dot_avx2(a: &[i8], b: &[i8]) -> i32 {
        let (a32, a_rem) = a.as_chunks::<32>();
        let (b32, b_rem) = b.as_chunks::<32>();
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        for (ac, bc) in a32.iter().zip(b32) {
            let ap = ac.as_ptr();
            let bp = bc.as_ptr();
            // SAFETY: Each 32-byte chunk covers ap[0..32] and bp[0..32]; unaligned loads are valid.
            unsafe {
                let va0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(ap.cast()));
                let vb0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.cast()));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(va0, vb0));
                let va1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(ap.add(16).cast()));
                let vb1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.add(16).cast()));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(va1, vb1));
            }
        }
        let (a16, a_tail) = a_rem.as_chunks::<16>();
        let (b16, b_tail) = b_rem.as_chunks::<16>();
        for (ac, bc) in a16.iter().zip(b16) {
            unsafe {
                let va = _mm256_cvtepi8_epi16(_mm_loadu_si128(ac.as_ptr().cast()));
                let vb = _mm256_cvtepi8_epi16(_mm_loadu_si128(bc.as_ptr().cast()));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(va, vb));
            }
        }
        let sum256 = _mm256_add_epi32(acc0, acc1);
        let lo = _mm256_castsi256_si128(sum256);
        let hi = _mm256_extracti128_si256::<1>(sum256);
        let s4 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0x4E>(s4));
        let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0xB1>(s2));
        _mm_cvtsi128_si32(s1).wrapping_add(dot_i8_scalar(a_tail, b_tail))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn bag_avx2(acc: &mut [i32], row: &[i8]) {
        let (acc16, acc_tail) = acc.as_chunks_mut::<16>();
        let (row16, row_tail) = row.as_chunks::<16>();
        for (ac, rc) in acc16.iter_mut().zip(row16) {
            let ap = ac.as_mut_ptr();
            let rp = rc.as_ptr();
            // SAFETY: Each 16-element chunk covers ap[0..16] (64 bytes) and rp[0..16] (16 bytes).
            unsafe {
                let v0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(rp.cast()));
                let v1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(rp.add(8).cast()));
                let a0 = _mm256_add_epi32(_mm256_loadu_si256(ap.cast()), v0);
                let a1 = _mm256_add_epi32(_mm256_loadu_si256(ap.add(8).cast()), v1);
                _mm256_storeu_si256(ap.cast(), a0);
                _mm256_storeu_si256(ap.add(8).cast(), a1);
            }
        }
        bag_sum_scalar(acc_tail, row_tail);
    }

    /// Fast AVX2 dot product when `b` elements are all non-negative (`0..=127`, e.g. CReLU).
    /// `_mm256_maddubs_epi16(u8_b, i8_a)` processes 32 products/instruction with zero saturation
    /// because `127 * (-128) * 2 = -32512 >= i16::MIN` and `127 * 127 * 2 = 32258 <= i16::MAX`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn dot_avx2_nonneg_rhs(a: &[i8], b: &[i8]) -> i32 {
        let (a64, a_rem) = a.as_chunks::<64>();
        let (b64, b_rem) = b.as_chunks::<64>();
        let ones = _mm256_set1_epi16(1);
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        for (ac, bc) in a64.iter().zip(b64) {
            let ap = ac.as_ptr();
            let bp = bc.as_ptr();
            // SAFETY: Each 64-byte chunk covers ap[0..64] and bp[0..64].
            unsafe {
                let p0 = _mm256_maddubs_epi16(
                    _mm256_loadu_si256(bp.cast()),
                    _mm256_loadu_si256(ap.cast()),
                );
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));
                let p1 = _mm256_maddubs_epi16(
                    _mm256_loadu_si256(bp.add(32).cast()),
                    _mm256_loadu_si256(ap.add(32).cast()),
                );
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones));
            }
        }
        let (a32, a_tail) = a_rem.as_chunks::<32>();
        let (b32, b_tail) = b_rem.as_chunks::<32>();
        for (ac, bc) in a32.iter().zip(b32) {
            unsafe {
                let p = _mm256_maddubs_epi16(
                    _mm256_loadu_si256(bc.as_ptr().cast()),
                    _mm256_loadu_si256(ac.as_ptr().cast()),
                );
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p, ones));
            }
        }
        let sum256 = _mm256_add_epi32(acc0, acc1);
        let lo = _mm256_castsi256_si128(sum256);
        let hi = _mm256_extracti128_si256::<1>(sum256);
        let s4 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0x4E>(s4));
        let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0xB1>(s2));
        _mm_cvtsi128_si32(s1).wrapping_add(dot_i8_scalar(a_tail, b_tail))
    }

    /// 4-row register-blocked AVX2 dot product sharing one `b` load per 32 bytes.
    /// Reduces all 4 `i32` sums jointly via `_mm256_hadd_epi32`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn dot4_avx2_nonneg_rhs(
        w0: &[i8],
        w1: &[i8],
        w2: &[i8],
        w3: &[i8],
        b: &[i8],
    ) -> [i32; 4] {
        let len = b.len();
        let chunks = len / 32;
        let ones = _mm256_set1_epi16(1);
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();
        let p0 = w0.as_ptr();
        let p1 = w1.as_ptr();
        let p2 = w2.as_ptr();
        let p3 = w3.as_ptr();
        let pb = b.as_ptr();
        for c in 0..chunks {
            let off = c * 32;
            // SAFETY: off + 32 <= len for all 5 equal-length slices.
            unsafe {
                let vb = _mm256_loadu_si256(pb.add(off).cast());
                let m0 = _mm256_maddubs_epi16(vb, _mm256_loadu_si256(p0.add(off).cast()));
                let m1 = _mm256_maddubs_epi16(vb, _mm256_loadu_si256(p1.add(off).cast()));
                let m2 = _mm256_maddubs_epi16(vb, _mm256_loadu_si256(p2.add(off).cast()));
                let m3 = _mm256_maddubs_epi16(vb, _mm256_loadu_si256(p3.add(off).cast()));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(m0, ones));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(m1, ones));
                acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(m2, ones));
                acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(m3, ones));
            }
        }
        let s01 = _mm256_hadd_epi32(acc0, acc1);
        let s23 = _mm256_hadd_epi32(acc2, acc3);
        let s0123 = _mm256_hadd_epi32(s01, s23);
        let sum128 = _mm_add_epi32(
            _mm256_castsi256_si128(s0123),
            _mm256_extracti128_si256::<1>(s0123),
        );
        let mut out = [0i32; 4];
        // SAFETY: out has 4 i32s (16 bytes).
        unsafe {
            _mm_storeu_si128(out.as_mut_ptr().cast(), sum128);
        }
        let tail = chunks * 32;
        if tail < len {
            out[0] = out[0].wrapping_add(dot_i8_scalar(&w0[tail..], &b[tail..]));
            out[1] = out[1].wrapping_add(dot_i8_scalar(&w1[tail..], &b[tail..]));
            out[2] = out[2].wrapping_add(dot_i8_scalar(&w2[tail..], &b[tail..]));
            out[3] = out[3].wrapping_add(dot_i8_scalar(&w3[tail..], &b[tail..]));
        }
        out
    }

    /// Fast exact AVX2 signed INT8 dot product when `b` is in `-127..=127` (`a` may be any `i8`).
    /// `abs_epi8(a)` yields `u8` in `0..=128`, `sign_epi8(b, a)` yields exact `-b` when `a < 0`
    /// (never overflowing because `b != -128`), and pairwise `maddubs_epi16` stays strictly
    /// within `[-32512, +32512]` (zero i16 saturation!). Bit-exact with `dot_i8_scalar`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn dot_avx2_signed_rhs127(a: &[i8], b: &[i8]) -> i32 {
        let len = b.len();
        let chunks = len / 32;
        let ones = _mm256_set1_epi16(1);
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let pairs = chunks / 2;
        for c in 0..pairs {
            let off0 = c * 64;
            let off1 = off0 + 32;
            unsafe {
                let va0 = _mm256_loadu_si256(pa.add(off0).cast());
                let vb0 = _mm256_loadu_si256(pb.add(off0).cast());
                let p0 = _mm256_maddubs_epi16(_mm256_abs_epi8(va0), _mm256_sign_epi8(vb0, va0));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));

                let va1 = _mm256_loadu_si256(pa.add(off1).cast());
                let vb1 = _mm256_loadu_si256(pb.add(off1).cast());
                let p1 = _mm256_maddubs_epi16(_mm256_abs_epi8(va1), _mm256_sign_epi8(vb1, va1));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones));
            }
        }
        if chunks & 1 != 0 {
            let off = pairs * 64;
            unsafe {
                let va = _mm256_loadu_si256(pa.add(off).cast());
                let vb = _mm256_loadu_si256(pb.add(off).cast());
                let p = _mm256_maddubs_epi16(_mm256_abs_epi8(va), _mm256_sign_epi8(vb, va));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p, ones));
            }
        }
        let sum256 = _mm256_add_epi32(acc0, acc1);
        let lo = _mm256_castsi256_si128(sum256);
        let hi = _mm256_extracti128_si256::<1>(sum256);
        let s4 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0x4E>(s4));
        let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0xB1>(s2));
        let tail = chunks * 32;
        _mm_cvtsi128_si32(s1).wrapping_add(dot_i8_scalar(&a[tail..], &b[tail..]))
    }

    /// 4-row register-blocked AVX2 signed dot product (`b` in `-127..=127`, `w0..w3` any `i8`).
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn dot4_avx2_signed_rhs127(
        w0: &[i8],
        w1: &[i8],
        w2: &[i8],
        w3: &[i8],
        b: &[i8],
    ) -> [i32; 4] {
        let len = b.len();
        let chunks = len / 32;
        let ones = _mm256_set1_epi16(1);
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();
        let p0 = w0.as_ptr();
        let p1 = w1.as_ptr();
        let p2 = w2.as_ptr();
        let p3 = w3.as_ptr();
        let pb = b.as_ptr();
        for c in 0..chunks {
            let off = c * 32;
            unsafe {
                let vb = _mm256_loadu_si256(pb.add(off).cast());
                let vw0 = _mm256_loadu_si256(p0.add(off).cast());
                let vw1 = _mm256_loadu_si256(p1.add(off).cast());
                let vw2 = _mm256_loadu_si256(p2.add(off).cast());
                let vw3 = _mm256_loadu_si256(p3.add(off).cast());
                let m0 = _mm256_maddubs_epi16(_mm256_abs_epi8(vw0), _mm256_sign_epi8(vb, vw0));
                let m1 = _mm256_maddubs_epi16(_mm256_abs_epi8(vw1), _mm256_sign_epi8(vb, vw1));
                let m2 = _mm256_maddubs_epi16(_mm256_abs_epi8(vw2), _mm256_sign_epi8(vb, vw2));
                let m3 = _mm256_maddubs_epi16(_mm256_abs_epi8(vw3), _mm256_sign_epi8(vb, vw3));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(m0, ones));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(m1, ones));
                acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(m2, ones));
                acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(m3, ones));
            }
        }
        let s01 = _mm256_hadd_epi32(acc0, acc1);
        let s23 = _mm256_hadd_epi32(acc2, acc3);
        let s0123 = _mm256_hadd_epi32(s01, s23);
        let sum128 = _mm_add_epi32(
            _mm256_castsi256_si128(s0123),
            _mm256_extracti128_si256::<1>(s0123),
        );
        let mut out = [0i32; 4];
        unsafe {
            _mm_storeu_si128(out.as_mut_ptr().cast(), sum128);
        }
        let tail = chunks * 32;
        if tail < len {
            out[0] = out[0].wrapping_add(dot_i8_scalar(&w0[tail..], &b[tail..]));
            out[1] = out[1].wrapping_add(dot_i8_scalar(&w1[tail..], &b[tail..]));
            out[2] = out[2].wrapping_add(dot_i8_scalar(&w2[tail..], &b[tail..]));
            out[3] = out[3].wrapping_add(dot_i8_scalar(&w3[tail..], &b[tail..]));
        }
        out
    }

    /// 4-row W × 2-token X register-blocked AVX2 INT8 GEMM microkernel.
    /// Uses 8 accumulators + `ones` + 2 token vectors + 4 scratch regs = 15 YMM regs (zero spills).
    /// Shares each weight load and `vpabsb` across 2 tokens (256 INT8 MACs per 32-byte K step).
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn dot4x2_avx2_signed_rhs127(
        w0: &[i8],
        w1: &[i8],
        w2: &[i8],
        w3: &[i8],
        x0: &[i8],
        x1: &[i8],
    ) -> [[i32; 2]; 4] {
        let len = x0.len();
        let chunks = len / 32;
        let ones = _mm256_set1_epi16(1);
        let mut acc00 = _mm256_setzero_si256();
        let mut acc01 = _mm256_setzero_si256();
        let mut acc10 = _mm256_setzero_si256();
        let mut acc11 = _mm256_setzero_si256();
        let mut acc20 = _mm256_setzero_si256();
        let mut acc21 = _mm256_setzero_si256();
        let mut acc30 = _mm256_setzero_si256();
        let mut acc31 = _mm256_setzero_si256();
        let p0 = w0.as_ptr();
        let p1 = w1.as_ptr();
        let p2 = w2.as_ptr();
        let p3 = w3.as_ptr();
        let px0 = x0.as_ptr();
        let px1 = x1.as_ptr();
        for c in 0..chunks {
            let off = c * 32;
            unsafe {
                let vx0 = _mm256_loadu_si256(px0.add(off).cast());
                let vx1 = _mm256_loadu_si256(px1.add(off).cast());

                let vw0 = _mm256_loadu_si256(p0.add(off).cast());
                let aw0 = _mm256_abs_epi8(vw0);
                let m00 = _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(vx0, vw0));
                let m01 = _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(vx1, vw0));
                acc00 = _mm256_add_epi32(acc00, _mm256_madd_epi16(m00, ones));
                acc01 = _mm256_add_epi32(acc01, _mm256_madd_epi16(m01, ones));

                let vw1 = _mm256_loadu_si256(p1.add(off).cast());
                let aw1 = _mm256_abs_epi8(vw1);
                let m10 = _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(vx0, vw1));
                let m11 = _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(vx1, vw1));
                acc10 = _mm256_add_epi32(acc10, _mm256_madd_epi16(m10, ones));
                acc11 = _mm256_add_epi32(acc11, _mm256_madd_epi16(m11, ones));

                let vw2 = _mm256_loadu_si256(p2.add(off).cast());
                let aw2 = _mm256_abs_epi8(vw2);
                let m20 = _mm256_maddubs_epi16(aw2, _mm256_sign_epi8(vx0, vw2));
                let m21 = _mm256_maddubs_epi16(aw2, _mm256_sign_epi8(vx1, vw2));
                acc20 = _mm256_add_epi32(acc20, _mm256_madd_epi16(m20, ones));
                acc21 = _mm256_add_epi32(acc21, _mm256_madd_epi16(m21, ones));

                let vw3 = _mm256_loadu_si256(p3.add(off).cast());
                let aw3 = _mm256_abs_epi8(vw3);
                let m30 = _mm256_maddubs_epi16(aw3, _mm256_sign_epi8(vx0, vw3));
                let m31 = _mm256_maddubs_epi16(aw3, _mm256_sign_epi8(vx1, vw3));
                acc30 = _mm256_add_epi32(acc30, _mm256_madd_epi16(m30, ones));
                acc31 = _mm256_add_epi32(acc31, _mm256_madd_epi16(m31, ones));
            }
        }
        let r0 = _mm256_hadd_epi32(
            _mm256_hadd_epi32(acc00, acc10),
            _mm256_hadd_epi32(acc20, acc30),
        );
        let r1 = _mm256_hadd_epi32(
            _mm256_hadd_epi32(acc01, acc11),
            _mm256_hadd_epi32(acc21, acc31),
        );
        let sum0 = _mm_add_epi32(_mm256_castsi256_si128(r0), _mm256_extracti128_si256::<1>(r0));
        let sum1 = _mm_add_epi32(_mm256_castsi256_si128(r1), _mm256_extracti128_si256::<1>(r1));
        let mut c0 = [0i32; 4];
        let mut c1 = [0i32; 4];
        unsafe {
            _mm_storeu_si128(c0.as_mut_ptr().cast(), sum0);
            _mm_storeu_si128(c1.as_mut_ptr().cast(), sum1);
        }
        let tail = chunks * 32;
        if tail < len {
            let ws = [w0, w1, w2, w3];
            for r in 0..4 {
                c0[r] = c0[r].wrapping_add(dot_i8_scalar(&ws[r][tail..], &x0[tail..]));
                c1[r] = c1[r].wrapping_add(dot_i8_scalar(&ws[r][tail..], &x1[tail..]));
            }
        }
        [
            [c0[0], c1[0]],
            [c0[1], c1[1]],
            [c0[2], c1[2]],
            [c0[3], c1[3]],
        ]
    }

    #[inline]
    pub(super) fn dot(a: &[i8], b: &[i8]) -> i32 {
        #[cfg(target_feature = "avx2")]
        {
            unsafe { dot_avx2(a, b) }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe { dot_avx2(a, b) }
            } else {
                dot_i8_scalar(a, b)
            }
        }
    }

    #[inline]
    pub(super) fn dot_nonneg_rhs(a: &[i8], b: &[i8]) -> i32 {
        #[cfg(target_feature = "avx2")]
        {
            unsafe { dot_avx2_nonneg_rhs(a, b) }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe { dot_avx2_nonneg_rhs(a, b) }
            } else {
                dot_i8_scalar(a, b)
            }
        }
    }

    #[inline]
    pub(super) fn dot4_nonneg_rhs(
        w0: &[i8],
        w1: &[i8],
        w2: &[i8],
        w3: &[i8],
        b: &[i8],
    ) -> [i32; 4] {
        #[cfg(target_feature = "avx2")]
        {
            unsafe { dot4_avx2_nonneg_rhs(w0, w1, w2, w3, b) }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe { dot4_avx2_nonneg_rhs(w0, w1, w2, w3, b) }
            } else {
                [
                    dot_i8_scalar(w0, b),
                    dot_i8_scalar(w1, b),
                    dot_i8_scalar(w2, b),
                    dot_i8_scalar(w3, b),
                ]
            }
        }
    }

    #[inline(always)]
    pub(super) fn has_avx512vnni() -> bool {
        #[cfg(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vnni"
        ))]
        {
            true
        }
        #[cfg(not(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vnni"
        )))]
        {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512vnni")
        }
    }

    #[target_feature(enable = "avx2", enable = "avx512f")]
    #[inline]
    unsafe fn fold_zmm_to_ymm(v: __m512i) -> __m256i {
        _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn reduce4_ymm(y0: __m256i, y1: __m256i, y2: __m256i, y3: __m256i) -> [i32; 4] {
        unsafe {
            let s01 = _mm256_hadd_epi32(y0, y1);
            let s23 = _mm256_hadd_epi32(y2, y3);
            let s0123 = _mm256_hadd_epi32(s01, s23);
            let sum128 = _mm_add_epi32(
                _mm256_castsi256_si128(s0123),
                _mm256_extracti128_si256::<1>(s0123),
            );
            let mut out = [0i32; 4];
            _mm_storeu_si128(out.as_mut_ptr().cast(), sum128);
            out
        }
    }

    /// Exact AVX-512 VNNI signed INT8 dot product using `vpdpbusd` (64 MACs/inst).
    /// Shifts `x` to unsigned `u = x ^ 0x80 = x + 128` and subtracts `128 * sum(w)` in exact `i32`.
    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512bw",
        enable = "avx512vl",
        enable = "avx512vnni"
    )]
    #[inline]
    unsafe fn dot_avx512vnni_signed_rhs127(w: &[i8], x: &[i8]) -> i32 {
        unsafe {
            let len = x.len();
            let pw = w.as_ptr();
            let px = x.as_ptr();
            let mut off = 0usize;
            let (mut yacc, mut ysw) = if len >= 64 {
                let ones = _mm512_set1_epi8(1);
                let flip = _mm512_set1_epi8(-128i8);
                let mut acc = _mm512_setzero_si512();
                let mut sw = _mm512_setzero_si512();
                while off + 64 <= len {
                    let vw = _mm512_loadu_si512(pw.add(off).cast());
                    let ux = _mm512_xor_si512(_mm512_loadu_si512(px.add(off).cast()), flip);
                    acc = _mm512_dpbusd_epi32(acc, ux, vw);
                    sw = _mm512_dpbusd_epi32(sw, ones, vw);
                    off += 64;
                }
                (fold_zmm_to_ymm(acc), fold_zmm_to_ymm(sw))
            } else {
                (_mm256_setzero_si256(), _mm256_setzero_si256())
            };
            if off + 32 <= len {
                let y_ones = _mm256_set1_epi8(1);
                let y_flip = _mm256_set1_epi8(-128i8);
                let vw = _mm256_loadu_si256(pw.add(off).cast());
                let ux = _mm256_xor_si256(_mm256_loadu_si256(px.add(off).cast()), y_flip);
                yacc = _mm256_dpbusd_epi32(yacc, ux, vw);
                ysw = _mm256_dpbusd_epi32(ysw, y_ones, vw);
                off += 32;
            }
            let sum256 = _mm256_sub_epi32(yacc, _mm256_slli_epi32::<7>(ysw));
            let lo = _mm256_castsi256_si128(sum256);
            let hi = _mm256_extracti128_si256::<1>(sum256);
            let s4 = _mm_add_epi32(lo, hi);
            let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0x4E>(s4));
            let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0xB1>(s2));
            _mm_cvtsi128_si32(s1).wrapping_add(dot_i8_scalar(&w[off..], &x[off..]))
        }
    }

    /// 4-row register-blocked AVX-512 VNNI signed INT8 dot product (64B ZMM + 32B YMM + tail).
    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512bw",
        enable = "avx512vl",
        enable = "avx512vnni"
    )]
    #[inline]
    unsafe fn dot4_avx512vnni_signed_rhs127(
        w0: &[i8],
        w1: &[i8],
        w2: &[i8],
        w3: &[i8],
        x: &[i8],
    ) -> [i32; 4] {
        unsafe {
            let len = x.len();
            let p0 = w0.as_ptr();
            let p1 = w1.as_ptr();
            let p2 = w2.as_ptr();
            let p3 = w3.as_ptr();
            let px = x.as_ptr();
            let mut off = 0usize;
            let (mut y0, mut y1, mut y2, mut y3, mut ysw0, mut ysw1, mut ysw2, mut ysw3) =
                if len >= 64 {
                    let ones = _mm512_set1_epi8(1);
                    let flip = _mm512_set1_epi8(-128i8);
                    let mut a0 = _mm512_setzero_si512();
                    let mut a1 = _mm512_setzero_si512();
                    let mut a2 = _mm512_setzero_si512();
                    let mut a3 = _mm512_setzero_si512();
                    let mut sw0 = _mm512_setzero_si512();
                    let mut sw1 = _mm512_setzero_si512();
                    let mut sw2 = _mm512_setzero_si512();
                    let mut sw3 = _mm512_setzero_si512();
                    while off + 64 <= len {
                        let ux = _mm512_xor_si512(_mm512_loadu_si512(px.add(off).cast()), flip);
                        let vw0 = _mm512_loadu_si512(p0.add(off).cast());
                        let vw1 = _mm512_loadu_si512(p1.add(off).cast());
                        let vw2 = _mm512_loadu_si512(p2.add(off).cast());
                        let vw3 = _mm512_loadu_si512(p3.add(off).cast());
                        a0 = _mm512_dpbusd_epi32(a0, ux, vw0);
                        a1 = _mm512_dpbusd_epi32(a1, ux, vw1);
                        a2 = _mm512_dpbusd_epi32(a2, ux, vw2);
                        a3 = _mm512_dpbusd_epi32(a3, ux, vw3);
                        sw0 = _mm512_dpbusd_epi32(sw0, ones, vw0);
                        sw1 = _mm512_dpbusd_epi32(sw1, ones, vw1);
                        sw2 = _mm512_dpbusd_epi32(sw2, ones, vw2);
                        sw3 = _mm512_dpbusd_epi32(sw3, ones, vw3);
                        off += 64;
                    }
                    (
                        fold_zmm_to_ymm(a0),
                        fold_zmm_to_ymm(a1),
                        fold_zmm_to_ymm(a2),
                        fold_zmm_to_ymm(a3),
                        fold_zmm_to_ymm(sw0),
                        fold_zmm_to_ymm(sw1),
                        fold_zmm_to_ymm(sw2),
                        fold_zmm_to_ymm(sw3),
                    )
                } else {
                    let z = _mm256_setzero_si256();
                    (z, z, z, z, z, z, z, z)
                };
            if off + 32 <= len {
                let y_ones = _mm256_set1_epi8(1);
                let y_flip = _mm256_set1_epi8(-128i8);
                let ux = _mm256_xor_si256(_mm256_loadu_si256(px.add(off).cast()), y_flip);
                let vw0 = _mm256_loadu_si256(p0.add(off).cast());
                let vw1 = _mm256_loadu_si256(p1.add(off).cast());
                let vw2 = _mm256_loadu_si256(p2.add(off).cast());
                let vw3 = _mm256_loadu_si256(p3.add(off).cast());
                y0 = _mm256_dpbusd_epi32(y0, ux, vw0);
                y1 = _mm256_dpbusd_epi32(y1, ux, vw1);
                y2 = _mm256_dpbusd_epi32(y2, ux, vw2);
                y3 = _mm256_dpbusd_epi32(y3, ux, vw3);
                ysw0 = _mm256_dpbusd_epi32(ysw0, y_ones, vw0);
                ysw1 = _mm256_dpbusd_epi32(ysw1, y_ones, vw1);
                ysw2 = _mm256_dpbusd_epi32(ysw2, y_ones, vw2);
                ysw3 = _mm256_dpbusd_epi32(ysw3, y_ones, vw3);
                off += 32;
            }
            y0 = _mm256_sub_epi32(y0, _mm256_slli_epi32::<7>(ysw0));
            y1 = _mm256_sub_epi32(y1, _mm256_slli_epi32::<7>(ysw1));
            y2 = _mm256_sub_epi32(y2, _mm256_slli_epi32::<7>(ysw2));
            y3 = _mm256_sub_epi32(y3, _mm256_slli_epi32::<7>(ysw3));
            let mut out = reduce4_ymm(y0, y1, y2, y3);
            if off < len {
                out[0] = out[0].wrapping_add(dot_i8_scalar(&w0[off..], &x[off..]));
                out[1] = out[1].wrapping_add(dot_i8_scalar(&w1[off..], &x[off..]));
                out[2] = out[2].wrapping_add(dot_i8_scalar(&w2[off..], &x[off..]));
                out[3] = out[3].wrapping_add(dot_i8_scalar(&w3[off..], &x[off..]));
            }
            out
        }
    }

    /// 4-row W × 2-token X register-blocked AVX-512 VNNI INT8 microkernel.
    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512bw",
        enable = "avx512vl",
        enable = "avx512vnni"
    )]
    #[inline]
    unsafe fn dot4x2_avx512vnni_signed_rhs127(
        w0: &[i8],
        w1: &[i8],
        w2: &[i8],
        w3: &[i8],
        x0: &[i8],
        x1: &[i8],
    ) -> [[i32; 2]; 4] {
        unsafe {
            let len = x0.len();
            let p0 = w0.as_ptr();
            let p1 = w1.as_ptr();
            let p2 = w2.as_ptr();
            let p3 = w3.as_ptr();
            let px0 = x0.as_ptr();
            let px1 = x1.as_ptr();
            let mut off = 0usize;
            let (
                mut y00,
                mut y01,
                mut y10,
                mut y11,
                mut y20,
                mut y21,
                mut y30,
                mut y31,
                mut ysw0,
                mut ysw1,
                mut ysw2,
                mut ysw3,
            ) = if len >= 64 {
                let ones = _mm512_set1_epi8(1);
                let flip = _mm512_set1_epi8(-128i8);
                let mut a00 = _mm512_setzero_si512();
                let mut a01 = _mm512_setzero_si512();
                let mut a10 = _mm512_setzero_si512();
                let mut a11 = _mm512_setzero_si512();
                let mut a20 = _mm512_setzero_si512();
                let mut a21 = _mm512_setzero_si512();
                let mut a30 = _mm512_setzero_si512();
                let mut a31 = _mm512_setzero_si512();
                let mut sw0 = _mm512_setzero_si512();
                let mut sw1 = _mm512_setzero_si512();
                let mut sw2 = _mm512_setzero_si512();
                let mut sw3 = _mm512_setzero_si512();
                while off + 64 <= len {
                    let ux0 = _mm512_xor_si512(_mm512_loadu_si512(px0.add(off).cast()), flip);
                    let ux1 = _mm512_xor_si512(_mm512_loadu_si512(px1.add(off).cast()), flip);

                    let vw0 = _mm512_loadu_si512(p0.add(off).cast());
                    sw0 = _mm512_dpbusd_epi32(sw0, ones, vw0);
                    a00 = _mm512_dpbusd_epi32(a00, ux0, vw0);
                    a01 = _mm512_dpbusd_epi32(a01, ux1, vw0);

                    let vw1 = _mm512_loadu_si512(p1.add(off).cast());
                    sw1 = _mm512_dpbusd_epi32(sw1, ones, vw1);
                    a10 = _mm512_dpbusd_epi32(a10, ux0, vw1);
                    a11 = _mm512_dpbusd_epi32(a11, ux1, vw1);

                    let vw2 = _mm512_loadu_si512(p2.add(off).cast());
                    sw2 = _mm512_dpbusd_epi32(sw2, ones, vw2);
                    a20 = _mm512_dpbusd_epi32(a20, ux0, vw2);
                    a21 = _mm512_dpbusd_epi32(a21, ux1, vw2);

                    let vw3 = _mm512_loadu_si512(p3.add(off).cast());
                    sw3 = _mm512_dpbusd_epi32(sw3, ones, vw3);
                    a30 = _mm512_dpbusd_epi32(a30, ux0, vw3);
                    a31 = _mm512_dpbusd_epi32(a31, ux1, vw3);

                    off += 64;
                }
                (
                    fold_zmm_to_ymm(a00),
                    fold_zmm_to_ymm(a01),
                    fold_zmm_to_ymm(a10),
                    fold_zmm_to_ymm(a11),
                    fold_zmm_to_ymm(a20),
                    fold_zmm_to_ymm(a21),
                    fold_zmm_to_ymm(a30),
                    fold_zmm_to_ymm(a31),
                    fold_zmm_to_ymm(sw0),
                    fold_zmm_to_ymm(sw1),
                    fold_zmm_to_ymm(sw2),
                    fold_zmm_to_ymm(sw3),
                )
            } else {
                let z = _mm256_setzero_si256();
                (z, z, z, z, z, z, z, z, z, z, z, z)
            };
            if off + 32 <= len {
                let y_ones = _mm256_set1_epi8(1);
                let y_flip = _mm256_set1_epi8(-128i8);
                let ux0 = _mm256_xor_si256(_mm256_loadu_si256(px0.add(off).cast()), y_flip);
                let ux1 = _mm256_xor_si256(_mm256_loadu_si256(px1.add(off).cast()), y_flip);

                let vw0 = _mm256_loadu_si256(p0.add(off).cast());
                ysw0 = _mm256_dpbusd_epi32(ysw0, y_ones, vw0);
                y00 = _mm256_dpbusd_epi32(y00, ux0, vw0);
                y01 = _mm256_dpbusd_epi32(y01, ux1, vw0);

                let vw1 = _mm256_loadu_si256(p1.add(off).cast());
                ysw1 = _mm256_dpbusd_epi32(ysw1, y_ones, vw1);
                y10 = _mm256_dpbusd_epi32(y10, ux0, vw1);
                y11 = _mm256_dpbusd_epi32(y11, ux1, vw1);

                let vw2 = _mm256_loadu_si256(p2.add(off).cast());
                ysw2 = _mm256_dpbusd_epi32(ysw2, y_ones, vw2);
                y20 = _mm256_dpbusd_epi32(y20, ux0, vw2);
                y21 = _mm256_dpbusd_epi32(y21, ux1, vw2);

                let vw3 = _mm256_loadu_si256(p3.add(off).cast());
                ysw3 = _mm256_dpbusd_epi32(ysw3, y_ones, vw3);
                y30 = _mm256_dpbusd_epi32(y30, ux0, vw3);
                y31 = _mm256_dpbusd_epi32(y31, ux1, vw3);

                off += 32;
            }
            let c0 = _mm256_slli_epi32::<7>(ysw0);
            let c1 = _mm256_slli_epi32::<7>(ysw1);
            let c2 = _mm256_slli_epi32::<7>(ysw2);
            let c3 = _mm256_slli_epi32::<7>(ysw3);
            let mut col0 = reduce4_ymm(
                _mm256_sub_epi32(y00, c0),
                _mm256_sub_epi32(y10, c1),
                _mm256_sub_epi32(y20, c2),
                _mm256_sub_epi32(y30, c3),
            );
            let mut col1 = reduce4_ymm(
                _mm256_sub_epi32(y01, c0),
                _mm256_sub_epi32(y11, c1),
                _mm256_sub_epi32(y21, c2),
                _mm256_sub_epi32(y31, c3),
            );
            if off < len {
                let ws = [w0, w1, w2, w3];
                for r in 0..4 {
                    col0[r] = col0[r].wrapping_add(dot_i8_scalar(&ws[r][off..], &x0[off..]));
                    col1[r] = col1[r].wrapping_add(dot_i8_scalar(&ws[r][off..], &x1[off..]));
                }
            }
            [
                [col0[0], col1[0]],
                [col0[1], col1[1]],
                [col0[2], col1[2]],
                [col0[3], col1[3]],
            ]
        }
    }

    /// 4-row W × 4-token X register-blocked AVX-512 VNNI INT8 GEMM microkernel.
    /// Uses 16 acc + 4 sw + 4 ux + 1 vw + 2 consts = 27/32 ZMM registers (zero spills),
    /// computing 1024 INT8 MACs per 64-byte K step (bit-exact with `dot_i8_scalar`).
    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512bw",
        enable = "avx512vl",
        enable = "avx512vnni"
    )]
    #[inline]
    unsafe fn dot4x4_avx512vnni_signed_rhs127(
        w0: &[i8],
        w1: &[i8],
        w2: &[i8],
        w3: &[i8],
        x0: &[i8],
        x1: &[i8],
        x2: &[i8],
        x3: &[i8],
    ) -> [[i32; 4]; 4] {
        unsafe {
            let len = x0.len();
            let p0 = w0.as_ptr();
            let p1 = w1.as_ptr();
            let p2 = w2.as_ptr();
            let p3 = w3.as_ptr();
            let px0 = x0.as_ptr();
            let px1 = x1.as_ptr();
            let px2 = x2.as_ptr();
            let px3 = x3.as_ptr();
            let mut off = 0usize;

            let (
                mut y00,
                mut y01,
                mut y02,
                mut y03,
                mut y10,
                mut y11,
                mut y12,
                mut y13,
                mut y20,
                mut y21,
                mut y22,
                mut y23,
                mut y30,
                mut y31,
                mut y32,
                mut y33,
                mut ysw0,
                mut ysw1,
                mut ysw2,
                mut ysw3,
            ) = if len >= 64 {
                let ones = _mm512_set1_epi8(1);
                let flip = _mm512_set1_epi8(-128i8);
                let mut a00 = _mm512_setzero_si512();
                let mut a01 = _mm512_setzero_si512();
                let mut a02 = _mm512_setzero_si512();
                let mut a03 = _mm512_setzero_si512();
                let mut a10 = _mm512_setzero_si512();
                let mut a11 = _mm512_setzero_si512();
                let mut a12 = _mm512_setzero_si512();
                let mut a13 = _mm512_setzero_si512();
                let mut a20 = _mm512_setzero_si512();
                let mut a21 = _mm512_setzero_si512();
                let mut a22 = _mm512_setzero_si512();
                let mut a23 = _mm512_setzero_si512();
                let mut a30 = _mm512_setzero_si512();
                let mut a31 = _mm512_setzero_si512();
                let mut a32 = _mm512_setzero_si512();
                let mut a33 = _mm512_setzero_si512();
                let mut sw0 = _mm512_setzero_si512();
                let mut sw1 = _mm512_setzero_si512();
                let mut sw2 = _mm512_setzero_si512();
                let mut sw3 = _mm512_setzero_si512();

                while off + 64 <= len {
                    let ux0 = _mm512_xor_si512(_mm512_loadu_si512(px0.add(off).cast()), flip);
                    let ux1 = _mm512_xor_si512(_mm512_loadu_si512(px1.add(off).cast()), flip);
                    let ux2 = _mm512_xor_si512(_mm512_loadu_si512(px2.add(off).cast()), flip);
                    let ux3 = _mm512_xor_si512(_mm512_loadu_si512(px3.add(off).cast()), flip);

                    let vw0 = _mm512_loadu_si512(p0.add(off).cast());
                    sw0 = _mm512_dpbusd_epi32(sw0, ones, vw0);
                    a00 = _mm512_dpbusd_epi32(a00, ux0, vw0);
                    a01 = _mm512_dpbusd_epi32(a01, ux1, vw0);
                    a02 = _mm512_dpbusd_epi32(a02, ux2, vw0);
                    a03 = _mm512_dpbusd_epi32(a03, ux3, vw0);

                    let vw1 = _mm512_loadu_si512(p1.add(off).cast());
                    sw1 = _mm512_dpbusd_epi32(sw1, ones, vw1);
                    a10 = _mm512_dpbusd_epi32(a10, ux0, vw1);
                    a11 = _mm512_dpbusd_epi32(a11, ux1, vw1);
                    a12 = _mm512_dpbusd_epi32(a12, ux2, vw1);
                    a13 = _mm512_dpbusd_epi32(a13, ux3, vw1);

                    let vw2 = _mm512_loadu_si512(p2.add(off).cast());
                    sw2 = _mm512_dpbusd_epi32(sw2, ones, vw2);
                    a20 = _mm512_dpbusd_epi32(a20, ux0, vw2);
                    a21 = _mm512_dpbusd_epi32(a21, ux1, vw2);
                    a22 = _mm512_dpbusd_epi32(a22, ux2, vw2);
                    a23 = _mm512_dpbusd_epi32(a23, ux3, vw2);

                    let vw3 = _mm512_loadu_si512(p3.add(off).cast());
                    sw3 = _mm512_dpbusd_epi32(sw3, ones, vw3);
                    a30 = _mm512_dpbusd_epi32(a30, ux0, vw3);
                    a31 = _mm512_dpbusd_epi32(a31, ux1, vw3);
                    a32 = _mm512_dpbusd_epi32(a32, ux2, vw3);
                    a33 = _mm512_dpbusd_epi32(a33, ux3, vw3);

                    off += 64;
                }
                (
                    fold_zmm_to_ymm(a00),
                    fold_zmm_to_ymm(a01),
                    fold_zmm_to_ymm(a02),
                    fold_zmm_to_ymm(a03),
                    fold_zmm_to_ymm(a10),
                    fold_zmm_to_ymm(a11),
                    fold_zmm_to_ymm(a12),
                    fold_zmm_to_ymm(a13),
                    fold_zmm_to_ymm(a20),
                    fold_zmm_to_ymm(a21),
                    fold_zmm_to_ymm(a22),
                    fold_zmm_to_ymm(a23),
                    fold_zmm_to_ymm(a30),
                    fold_zmm_to_ymm(a31),
                    fold_zmm_to_ymm(a32),
                    fold_zmm_to_ymm(a33),
                    fold_zmm_to_ymm(sw0),
                    fold_zmm_to_ymm(sw1),
                    fold_zmm_to_ymm(sw2),
                    fold_zmm_to_ymm(sw3),
                )
            } else {
                let z = _mm256_setzero_si256();
                (z, z, z, z, z, z, z, z, z, z, z, z, z, z, z, z, z, z, z, z)
            };

            if off + 32 <= len {
                let y_ones = _mm256_set1_epi8(1);
                let y_flip = _mm256_set1_epi8(-128i8);
                let ux0 = _mm256_xor_si256(_mm256_loadu_si256(px0.add(off).cast()), y_flip);
                let ux1 = _mm256_xor_si256(_mm256_loadu_si256(px1.add(off).cast()), y_flip);
                let ux2 = _mm256_xor_si256(_mm256_loadu_si256(px2.add(off).cast()), y_flip);
                let ux3 = _mm256_xor_si256(_mm256_loadu_si256(px3.add(off).cast()), y_flip);

                let vw0 = _mm256_loadu_si256(p0.add(off).cast());
                ysw0 = _mm256_dpbusd_epi32(ysw0, y_ones, vw0);
                y00 = _mm256_dpbusd_epi32(y00, ux0, vw0);
                y01 = _mm256_dpbusd_epi32(y01, ux1, vw0);
                y02 = _mm256_dpbusd_epi32(y02, ux2, vw0);
                y03 = _mm256_dpbusd_epi32(y03, ux3, vw0);

                let vw1 = _mm256_loadu_si256(p1.add(off).cast());
                ysw1 = _mm256_dpbusd_epi32(ysw1, y_ones, vw1);
                y10 = _mm256_dpbusd_epi32(y10, ux0, vw1);
                y11 = _mm256_dpbusd_epi32(y11, ux1, vw1);
                y12 = _mm256_dpbusd_epi32(y12, ux2, vw1);
                y13 = _mm256_dpbusd_epi32(y13, ux3, vw1);

                let vw2 = _mm256_loadu_si256(p2.add(off).cast());
                ysw2 = _mm256_dpbusd_epi32(ysw2, y_ones, vw2);
                y20 = _mm256_dpbusd_epi32(y20, ux0, vw2);
                y21 = _mm256_dpbusd_epi32(y21, ux1, vw2);
                y22 = _mm256_dpbusd_epi32(y22, ux2, vw2);
                y23 = _mm256_dpbusd_epi32(y23, ux3, vw2);

                let vw3 = _mm256_loadu_si256(p3.add(off).cast());
                ysw3 = _mm256_dpbusd_epi32(ysw3, y_ones, vw3);
                y30 = _mm256_dpbusd_epi32(y30, ux0, vw3);
                y31 = _mm256_dpbusd_epi32(y31, ux1, vw3);
                y32 = _mm256_dpbusd_epi32(y32, ux2, vw3);
                y33 = _mm256_dpbusd_epi32(y33, ux3, vw3);

                off += 32;
            }

            let c0 = _mm256_slli_epi32::<7>(ysw0);
            let c1 = _mm256_slli_epi32::<7>(ysw1);
            let c2 = _mm256_slli_epi32::<7>(ysw2);
            let c3 = _mm256_slli_epi32::<7>(ysw3);
            let mut col0 = reduce4_ymm(
                _mm256_sub_epi32(y00, c0),
                _mm256_sub_epi32(y10, c1),
                _mm256_sub_epi32(y20, c2),
                _mm256_sub_epi32(y30, c3),
            );
            let mut col1 = reduce4_ymm(
                _mm256_sub_epi32(y01, c0),
                _mm256_sub_epi32(y11, c1),
                _mm256_sub_epi32(y21, c2),
                _mm256_sub_epi32(y31, c3),
            );
            let mut col2 = reduce4_ymm(
                _mm256_sub_epi32(y02, c0),
                _mm256_sub_epi32(y12, c1),
                _mm256_sub_epi32(y22, c2),
                _mm256_sub_epi32(y32, c3),
            );
            let mut col3 = reduce4_ymm(
                _mm256_sub_epi32(y03, c0),
                _mm256_sub_epi32(y13, c1),
                _mm256_sub_epi32(y23, c2),
                _mm256_sub_epi32(y33, c3),
            );
            if off < len {
                let ws = [w0, w1, w2, w3];
                for r in 0..4 {
                    col0[r] = col0[r].wrapping_add(dot_i8_scalar(&ws[r][off..], &x0[off..]));
                    col1[r] = col1[r].wrapping_add(dot_i8_scalar(&ws[r][off..], &x1[off..]));
                    col2[r] = col2[r].wrapping_add(dot_i8_scalar(&ws[r][off..], &x2[off..]));
                    col3[r] = col3[r].wrapping_add(dot_i8_scalar(&ws[r][off..], &x3[off..]));
                }
            }
            [
                [col0[0], col1[0], col2[0], col3[0]],
                [col0[1], col1[1], col2[1], col3[1]],
                [col0[2], col1[2], col2[2], col3[2]],
                [col0[3], col1[3], col2[3], col3[3]],
            ]
        }
    }

    #[inline]
    pub(super) fn dot_signed_rhs127(a: &[i8], b: &[i8]) -> i32 {
        if b.len() < 32 {
            return dot_i8_scalar(a, b);
        }
        if b.len() >= 64 && has_avx512vnni() {
            return unsafe { dot_avx512vnni_signed_rhs127(a, b) };
        }
        #[cfg(target_feature = "avx2")]
        {
            unsafe { dot_avx2_signed_rhs127(a, b) }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe { dot_avx2_signed_rhs127(a, b) }
            } else {
                dot_i8_scalar(a, b)
            }
        }
    }

    #[inline]
    pub(super) fn dot4_signed_rhs127(
        w0: &[i8],
        w1: &[i8],
        w2: &[i8],
        w3: &[i8],
        b: &[i8],
    ) -> [i32; 4] {
        if b.len() < 32 {
            return [
                dot_i8_scalar(w0, b),
                dot_i8_scalar(w1, b),
                dot_i8_scalar(w2, b),
                dot_i8_scalar(w3, b),
            ];
        }
        if b.len() >= 64 && has_avx512vnni() {
            return unsafe { dot4_avx512vnni_signed_rhs127(w0, w1, w2, w3, b) };
        }
        #[cfg(target_feature = "avx2")]
        {
            unsafe { dot4_avx2_signed_rhs127(w0, w1, w2, w3, b) }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe { dot4_avx2_signed_rhs127(w0, w1, w2, w3, b) }
            } else {
                [
                    dot_i8_scalar(w0, b),
                    dot_i8_scalar(w1, b),
                    dot_i8_scalar(w2, b),
                    dot_i8_scalar(w3, b),
                ]
            }
        }
    }

    #[inline]
    pub(super) fn dot4x2_signed_rhs127(
        w0: &[i8],
        w1: &[i8],
        w2: &[i8],
        w3: &[i8],
        x0: &[i8],
        x1: &[i8],
    ) -> [[i32; 2]; 4] {
        if x0.len() < 32 {
            return [
                [dot_i8_scalar(w0, x0), dot_i8_scalar(w0, x1)],
                [dot_i8_scalar(w1, x0), dot_i8_scalar(w1, x1)],
                [dot_i8_scalar(w2, x0), dot_i8_scalar(w2, x1)],
                [dot_i8_scalar(w3, x0), dot_i8_scalar(w3, x1)],
            ];
        }
        if x0.len() >= 64 && has_avx512vnni() {
            return unsafe { dot4x2_avx512vnni_signed_rhs127(w0, w1, w2, w3, x0, x1) };
        }
        #[cfg(target_feature = "avx2")]
        {
            unsafe { dot4x2_avx2_signed_rhs127(w0, w1, w2, w3, x0, x1) }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe { dot4x2_avx2_signed_rhs127(w0, w1, w2, w3, x0, x1) }
            } else {
                [
                    [dot_i8_scalar(w0, x0), dot_i8_scalar(w0, x1)],
                    [dot_i8_scalar(w1, x0), dot_i8_scalar(w1, x1)],
                    [dot_i8_scalar(w2, x0), dot_i8_scalar(w2, x1)],
                    [dot_i8_scalar(w3, x0), dot_i8_scalar(w3, x1)],
                ]
            }
        }
    }

    #[inline]
    pub(super) fn dot4x4_signed_rhs127(
        w0: &[i8],
        w1: &[i8],
        w2: &[i8],
        w3: &[i8],
        x0: &[i8],
        x1: &[i8],
        x2: &[i8],
        x3: &[i8],
    ) -> [[i32; 4]; 4] {
        if x0.len() >= 64 && has_avx512vnni() {
            return unsafe { dot4x4_avx512vnni_signed_rhs127(w0, w1, w2, w3, x0, x1, x2, x3) };
        }
        let a = dot4x2_signed_rhs127(w0, w1, w2, w3, x0, x1);
        let b = dot4x2_signed_rhs127(w0, w1, w2, w3, x2, x3);
        [
            [a[0][0], a[0][1], b[0][0], b[0][1]],
            [a[1][0], a[1][1], b[1][0], b[1][1]],
            [a[2][0], a[2][1], b[2][0], b[2][1]],
            [a[3][0], a[3][1], b[3][0], b[3][1]],
        ]
    }

    #[inline]
    pub(super) fn bag(acc: &mut [i32], row: &[i8]) {
        #[cfg(target_feature = "avx2")]
        {
            unsafe { bag_avx2(acc, row) }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe { bag_avx2(acc, row) }
            } else {
                bag_sum_scalar(acc, row)
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod simd {
    use super::{bag_sum_scalar, dot_i8_scalar};
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn neon_sdot(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        unsafe {
            std::arch::asm!(
                "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                acc = inout(vreg) acc,
                a = in(vreg) a,
                b = in(vreg) b,
                options(pure, nomem, nostack),
            );
        }
        acc
    }

    #[target_feature(enable = "dotprod")]
    #[inline]
    unsafe fn dot_dotprod(a: &[i8], b: &[i8]) -> i32 {
        let (a64, a_rem) = a.as_chunks::<64>();
        let (b64, b_rem) = b.as_chunks::<64>();
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut acc2 = vdupq_n_s32(0);
        let mut acc3 = vdupq_n_s32(0);
        for (ac, bc) in a64.iter().zip(b64) {
            let ap = ac.as_ptr();
            let bp = bc.as_ptr();
            // SAFETY: Each 64-byte chunk covers ap[0..64] and bp[0..64].
            unsafe {
                acc0 = neon_sdot(acc0, vld1q_s8(ap), vld1q_s8(bp));
                acc1 = neon_sdot(acc1, vld1q_s8(ap.add(16)), vld1q_s8(bp.add(16)));
                acc2 = neon_sdot(acc2, vld1q_s8(ap.add(32)), vld1q_s8(bp.add(32)));
                acc3 = neon_sdot(acc3, vld1q_s8(ap.add(48)), vld1q_s8(bp.add(48)));
            }
        }
        let (a16, a_tail) = a_rem.as_chunks::<16>();
        let (b16, b_tail) = b_rem.as_chunks::<16>();
        for (ac, bc) in a16.iter().zip(b16) {
            // SAFETY: Each 16-byte chunk covers ac[0..16] and bc[0..16].
            unsafe {
                acc0 = neon_sdot(acc0, vld1q_s8(ac.as_ptr()), vld1q_s8(bc.as_ptr()));
            }
        }
        let sum = vaddvq_s32(vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3)));
        sum.wrapping_add(dot_i8_scalar(a_tail, b_tail))
    }

    /// 4-row register-blocked NEON `sdot` kernel sharing one `b` load per 16 bytes.
    #[target_feature(enable = "dotprod")]
    #[inline]
    unsafe fn dot4_dotprod(
        w0: &[i8],
        w1: &[i8],
        w2: &[i8],
        w3: &[i8],
        b: &[i8],
    ) -> [i32; 4] {
        let len = b.len();
        let chunks = len / 16;
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut acc2 = vdupq_n_s32(0);
        let mut acc3 = vdupq_n_s32(0);
        let p0 = w0.as_ptr();
        let p1 = w1.as_ptr();
        let p2 = w2.as_ptr();
        let p3 = w3.as_ptr();
        let pb = b.as_ptr();
        for c in 0..chunks {
            let off = c * 16;
            // SAFETY: off + 16 <= len for all 5 equal-length slices.
            unsafe {
                let vb = vld1q_s8(pb.add(off));
                acc0 = neon_sdot(acc0, vld1q_s8(p0.add(off)), vb);
                acc1 = neon_sdot(acc1, vld1q_s8(p1.add(off)), vb);
                acc2 = neon_sdot(acc2, vld1q_s8(p2.add(off)), vb);
                acc3 = neon_sdot(acc3, vld1q_s8(p3.add(off)), vb);
            }
        }
        let res = vpaddq_s32(vpaddq_s32(acc0, acc1), vpaddq_s32(acc2, acc3));
        let mut out = [0i32; 4];
        // SAFETY: out has 4 i32s (16 bytes).
        unsafe {
            vst1q_s32(out.as_mut_ptr(), res);
        }
        let tail = chunks * 16;
        if tail < len {
            out[0] = out[0].wrapping_add(dot_i8_scalar(&w0[tail..], &b[tail..]));
            out[1] = out[1].wrapping_add(dot_i8_scalar(&w1[tail..], &b[tail..]));
            out[2] = out[2].wrapping_add(dot_i8_scalar(&w2[tail..], &b[tail..]));
            out[3] = out[3].wrapping_add(dot_i8_scalar(&w3[tail..], &b[tail..]));
        }
        out
    }

    #[cfg(not(target_feature = "dotprod"))]
    #[inline]
    fn dot_neon_baseline(a: &[i8], b: &[i8]) -> i32 {
        let (a16, a_tail) = a.as_chunks::<16>();
        let (b16, b_tail) = b.as_chunks::<16>();
        // SAFETY: NEON is mandatory on aarch64. vmull_s8 produces exact signed i16
        // products in [-16256, 16384], and vpadalq_s16 widens to i32 before adding.
        let sum = unsafe {
            let mut acc0 = vdupq_n_s32(0);
            let mut acc1 = vdupq_n_s32(0);
            for (ac, bc) in a16.iter().zip(b16) {
                let va = vld1q_s8(ac.as_ptr());
                let vb = vld1q_s8(bc.as_ptr());
                let p_lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
                let p_hi = vmull_high_s8(va, vb);
                acc0 = vpadalq_s16(acc0, p_lo);
                acc1 = vpadalq_s16(acc1, p_hi);
            }
            vaddvq_s32(vaddq_s32(acc0, acc1))
        };
        sum.wrapping_add(dot_i8_scalar(a_tail, b_tail))
    }

    #[inline]
    pub(super) fn dot(a: &[i8], b: &[i8]) -> i32 {
        #[cfg(target_feature = "dotprod")]
        {
            // SAFETY: compile-time target_feature = "dotprod" guarantees sdot support.
            unsafe { dot_dotprod(a, b) }
        }
        #[cfg(not(target_feature = "dotprod"))]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                // SAFETY: runtime feature check confirmed dotprod support.
                unsafe { dot_dotprod(a, b) }
            } else {
                dot_neon_baseline(a, b)
            }
        }
    }

    /// 4-row W × 2-token X NEON `sdot` microkernel.
    #[target_feature(enable = "dotprod")]
    #[inline]
    unsafe fn dot4x2_dotprod(
        w0: &[i8],
        w1: &[i8],
        w2: &[i8],
        w3: &[i8],
        x0: &[i8],
        x1: &[i8],
    ) -> [[i32; 2]; 4] {
        let len = x0.len();
        let chunks = len / 16;
        let mut a00 = vdupq_n_s32(0);
        let mut a01 = vdupq_n_s32(0);
        let mut a10 = vdupq_n_s32(0);
        let mut a11 = vdupq_n_s32(0);
        let mut a20 = vdupq_n_s32(0);
        let mut a21 = vdupq_n_s32(0);
        let mut a30 = vdupq_n_s32(0);
        let mut a31 = vdupq_n_s32(0);
        let p0 = w0.as_ptr();
        let p1 = w1.as_ptr();
        let p2 = w2.as_ptr();
        let p3 = w3.as_ptr();
        let px0 = x0.as_ptr();
        let px1 = x1.as_ptr();
        for c in 0..chunks {
            let off = c * 16;
            unsafe {
                let vx0 = vld1q_s8(px0.add(off));
                let vx1 = vld1q_s8(px1.add(off));
                let vw0 = vld1q_s8(p0.add(off));
                let vw1 = vld1q_s8(p1.add(off));
                let vw2 = vld1q_s8(p2.add(off));
                let vw3 = vld1q_s8(p3.add(off));
                a00 = neon_sdot(a00, vw0, vx0);
                a01 = neon_sdot(a01, vw0, vx1);
                a10 = neon_sdot(a10, vw1, vx0);
                a11 = neon_sdot(a11, vw1, vx1);
                a20 = neon_sdot(a20, vw2, vx0);
                a21 = neon_sdot(a21, vw2, vx1);
                a30 = neon_sdot(a30, vw3, vx0);
                a31 = neon_sdot(a31, vw3, vx1);
            }
        }
        let r0 = vpaddq_s32(vpaddq_s32(a00, a10), vpaddq_s32(a20, a30));
        let r1 = vpaddq_s32(vpaddq_s32(a01, a11), vpaddq_s32(a21, a31));
        let mut c0 = [0i32; 4];
        let mut c1 = [0i32; 4];
        unsafe {
            vst1q_s32(c0.as_mut_ptr(), r0);
            vst1q_s32(c1.as_mut_ptr(), r1);
        }
        let tail = chunks * 16;
        if tail < len {
            let ws = [w0, w1, w2, w3];
            for r in 0..4 {
                c0[r] = c0[r].wrapping_add(dot_i8_scalar(&ws[r][tail..], &x0[tail..]));
                c1[r] = c1[r].wrapping_add(dot_i8_scalar(&ws[r][tail..], &x1[tail..]));
            }
        }
        [
            [c0[0], c1[0]],
            [c0[1], c1[1]],
            [c0[2], c1[2]],
            [c0[3], c1[3]],
        ]
    }

    #[inline(always)]
    pub(super) fn has_i8mm() -> bool {
        #[cfg(target_feature = "i8mm")]
        {
            true
        }
        #[cfg(not(target_feature = "i8mm"))]
        {
            std::arch::is_aarch64_feature_detected!("i8mm")
        }
    }

    #[inline(always)]
    unsafe fn neon_smmla(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        unsafe {
            std::arch::asm!(
                "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                acc = inout(vreg) acc,
                a = in(vreg) a,
                b = in(vreg) b,
                options(pure, nomem, nostack),
            );
        }
        acc
    }

    #[inline(always)]
    unsafe fn pack_pair_16(a: int8x16_t, b: int8x16_t) -> (int8x16_t, int8x16_t) {
        unsafe {
            let a64 = vreinterpretq_s64_s8(a);
            let b64 = vreinterpretq_s64_s8(b);
            (
                vreinterpretq_s8_s64(vzip1q_s64(a64, b64)),
                vreinterpretq_s8_s64(vzip2q_s64(a64, b64)),
            )
        }
    }

    /// 4-row W × 4-token X NEON `sdot` microkernel (16 explicit accumulators + 32B K-unroll).
    #[target_feature(enable = "dotprod")]
    #[inline]
    unsafe fn dot4x4_dotprod(
        w0: &[i8],
        w1: &[i8],
        w2: &[i8],
        w3: &[i8],
        x0: &[i8],
        x1: &[i8],
        x2: &[i8],
        x3: &[i8],
    ) -> [[i32; 4]; 4] {
        unsafe {
            let len = x0.len();
            let mut a00 = vdupq_n_s32(0);
            let mut a01 = vdupq_n_s32(0);
            let mut a02 = vdupq_n_s32(0);
            let mut a03 = vdupq_n_s32(0);
            let mut a10 = vdupq_n_s32(0);
            let mut a11 = vdupq_n_s32(0);
            let mut a12 = vdupq_n_s32(0);
            let mut a13 = vdupq_n_s32(0);
            let mut a20 = vdupq_n_s32(0);
            let mut a21 = vdupq_n_s32(0);
            let mut a22 = vdupq_n_s32(0);
            let mut a23 = vdupq_n_s32(0);
            let mut a30 = vdupq_n_s32(0);
            let mut a31 = vdupq_n_s32(0);
            let mut a32 = vdupq_n_s32(0);
            let mut a33 = vdupq_n_s32(0);
            let p0 = w0.as_ptr();
            let p1 = w1.as_ptr();
            let p2 = w2.as_ptr();
            let p3 = w3.as_ptr();
            let px0 = x0.as_ptr();
            let px1 = x1.as_ptr();
            let px2 = x2.as_ptr();
            let px3 = x3.as_ptr();
            let mut off = 0usize;
            while off + 32 <= len {
                let vx0 = vld1q_s8(px0.add(off));
                let vx1 = vld1q_s8(px1.add(off));
                let vx2 = vld1q_s8(px2.add(off));
                let vx3 = vld1q_s8(px3.add(off));

                let vw0 = vld1q_s8(p0.add(off));
                a00 = neon_sdot(a00, vw0, vx0);
                a01 = neon_sdot(a01, vw0, vx1);
                a02 = neon_sdot(a02, vw0, vx2);
                a03 = neon_sdot(a03, vw0, vx3);

                let vw1 = vld1q_s8(p1.add(off));
                a10 = neon_sdot(a10, vw1, vx0);
                a11 = neon_sdot(a11, vw1, vx1);
                a12 = neon_sdot(a12, vw1, vx2);
                a13 = neon_sdot(a13, vw1, vx3);

                let vw2 = vld1q_s8(p2.add(off));
                a20 = neon_sdot(a20, vw2, vx0);
                a21 = neon_sdot(a21, vw2, vx1);
                a22 = neon_sdot(a22, vw2, vx2);
                a23 = neon_sdot(a23, vw2, vx3);

                let vw3 = vld1q_s8(p3.add(off));
                a30 = neon_sdot(a30, vw3, vx0);
                a31 = neon_sdot(a31, vw3, vx1);
                a32 = neon_sdot(a32, vw3, vx2);
                a33 = neon_sdot(a33, vw3, vx3);

                let off1 = off + 16;
                let vx0b = vld1q_s8(px0.add(off1));
                let vx1b = vld1q_s8(px1.add(off1));
                let vx2b = vld1q_s8(px2.add(off1));
                let vx3b = vld1q_s8(px3.add(off1));

                let vw0b = vld1q_s8(p0.add(off1));
                a00 = neon_sdot(a00, vw0b, vx0b);
                a01 = neon_sdot(a01, vw0b, vx1b);
                a02 = neon_sdot(a02, vw0b, vx2b);
                a03 = neon_sdot(a03, vw0b, vx3b);

                let vw1b = vld1q_s8(p1.add(off1));
                a10 = neon_sdot(a10, vw1b, vx0b);
                a11 = neon_sdot(a11, vw1b, vx1b);
                a12 = neon_sdot(a12, vw1b, vx2b);
                a13 = neon_sdot(a13, vw1b, vx3b);

                let vw2b = vld1q_s8(p2.add(off1));
                a20 = neon_sdot(a20, vw2b, vx0b);
                a21 = neon_sdot(a21, vw2b, vx1b);
                a22 = neon_sdot(a22, vw2b, vx2b);
                a23 = neon_sdot(a23, vw2b, vx3b);

                let vw3b = vld1q_s8(p3.add(off1));
                a30 = neon_sdot(a30, vw3b, vx0b);
                a31 = neon_sdot(a31, vw3b, vx1b);
                a32 = neon_sdot(a32, vw3b, vx2b);
                a33 = neon_sdot(a33, vw3b, vx3b);

                off += 32;
            }
            if off + 16 <= len {
                let vx0 = vld1q_s8(px0.add(off));
                let vx1 = vld1q_s8(px1.add(off));
                let vx2 = vld1q_s8(px2.add(off));
                let vx3 = vld1q_s8(px3.add(off));

                let vw0 = vld1q_s8(p0.add(off));
                a00 = neon_sdot(a00, vw0, vx0);
                a01 = neon_sdot(a01, vw0, vx1);
                a02 = neon_sdot(a02, vw0, vx2);
                a03 = neon_sdot(a03, vw0, vx3);

                let vw1 = vld1q_s8(p1.add(off));
                a10 = neon_sdot(a10, vw1, vx0);
                a11 = neon_sdot(a11, vw1, vx1);
                a12 = neon_sdot(a12, vw1, vx2);
                a13 = neon_sdot(a13, vw1, vx3);

                let vw2 = vld1q_s8(p2.add(off));
                a20 = neon_sdot(a20, vw2, vx0);
                a21 = neon_sdot(a21, vw2, vx1);
                a22 = neon_sdot(a22, vw2, vx2);
                a23 = neon_sdot(a23, vw2, vx3);

                let vw3 = vld1q_s8(p3.add(off));
                a30 = neon_sdot(a30, vw3, vx0);
                a31 = neon_sdot(a31, vw3, vx1);
                a32 = neon_sdot(a32, vw3, vx2);
                a33 = neon_sdot(a33, vw3, vx3);

                off += 16;
            }
            let mut out = [[0i32; 4]; 4];
            vst1q_s32(out[0].as_mut_ptr(), vpaddq_s32(vpaddq_s32(a00, a01), vpaddq_s32(a02, a03)));
            vst1q_s32(out[1].as_mut_ptr(), vpaddq_s32(vpaddq_s32(a10, a11), vpaddq_s32(a12, a13)));
            vst1q_s32(out[2].as_mut_ptr(), vpaddq_s32(vpaddq_s32(a20, a21), vpaddq_s32(a22, a23)));
            vst1q_s32(out[3].as_mut_ptr(), vpaddq_s32(vpaddq_s32(a30, a31), vpaddq_s32(a32, a33)));
            if off < len {
                let ws = [w0, w1, w2, w3];
                let xs = [x0, x1, x2, x3];
                for r in 0..4 {
                    for t in 0..4 {
                        out[r][t] =
                            out[r][t].wrapping_add(dot_i8_scalar(&ws[r][off..], &xs[t][off..]));
                    }
                }
            }
            out
        }
    }

    /// 8-row W × 8-token X ARMv8.6-A `i8mm` (`smmla`) microkernel.
    /// Uses 16 accumulators + 8 x-vecs + 4 scratch = 28/32 NEON regs (zero spills),
    /// computing 1024 signed INT8 MACs per 16-byte K step with zero horizontal reduction.
    #[target_feature(enable = "i8mm")]
    #[inline]
    unsafe fn dot8x8_i8mm(w: [&[i8]; 8], x: [&[i8]; 8]) -> [[i32; 8]; 8] {
        unsafe {
            let len = x[0].len();
            let pw0 = w[0].as_ptr();
            let pw1 = w[1].as_ptr();
            let pw2 = w[2].as_ptr();
            let pw3 = w[3].as_ptr();
            let pw4 = w[4].as_ptr();
            let pw5 = w[5].as_ptr();
            let pw6 = w[6].as_ptr();
            let pw7 = w[7].as_ptr();
            let px0 = x[0].as_ptr();
            let px1 = x[1].as_ptr();
            let px2 = x[2].as_ptr();
            let px3 = x[3].as_ptr();
            let px4 = x[4].as_ptr();
            let px5 = x[5].as_ptr();
            let px6 = x[6].as_ptr();
            let px7 = x[7].as_ptr();

            let mut c00 = vdupq_n_s32(0);
            let mut c01 = vdupq_n_s32(0);
            let mut c02 = vdupq_n_s32(0);
            let mut c03 = vdupq_n_s32(0);
            let mut c10 = vdupq_n_s32(0);
            let mut c11 = vdupq_n_s32(0);
            let mut c12 = vdupq_n_s32(0);
            let mut c13 = vdupq_n_s32(0);
            let mut c20 = vdupq_n_s32(0);
            let mut c21 = vdupq_n_s32(0);
            let mut c22 = vdupq_n_s32(0);
            let mut c23 = vdupq_n_s32(0);
            let mut c30 = vdupq_n_s32(0);
            let mut c31 = vdupq_n_s32(0);
            let mut c32 = vdupq_n_s32(0);
            let mut c33 = vdupq_n_s32(0);

            let mut off = 0usize;
            while off + 16 <= len {
                let (x01_lo, x01_hi) = pack_pair_16(vld1q_s8(px0.add(off)), vld1q_s8(px1.add(off)));
                let (x23_lo, x23_hi) = pack_pair_16(vld1q_s8(px2.add(off)), vld1q_s8(px3.add(off)));
                let (x45_lo, x45_hi) = pack_pair_16(vld1q_s8(px4.add(off)), vld1q_s8(px5.add(off)));
                let (x67_lo, x67_hi) = pack_pair_16(vld1q_s8(px6.add(off)), vld1q_s8(px7.add(off)));

                let (w01_lo, w01_hi) = pack_pair_16(vld1q_s8(pw0.add(off)), vld1q_s8(pw1.add(off)));
                c00 = neon_smmla(c00, w01_lo, x01_lo);
                c01 = neon_smmla(c01, w01_lo, x23_lo);
                c02 = neon_smmla(c02, w01_lo, x45_lo);
                c03 = neon_smmla(c03, w01_lo, x67_lo);
                c00 = neon_smmla(c00, w01_hi, x01_hi);
                c01 = neon_smmla(c01, w01_hi, x23_hi);
                c02 = neon_smmla(c02, w01_hi, x45_hi);
                c03 = neon_smmla(c03, w01_hi, x67_hi);

                let (w23_lo, w23_hi) = pack_pair_16(vld1q_s8(pw2.add(off)), vld1q_s8(pw3.add(off)));
                c10 = neon_smmla(c10, w23_lo, x01_lo);
                c11 = neon_smmla(c11, w23_lo, x23_lo);
                c12 = neon_smmla(c12, w23_lo, x45_lo);
                c13 = neon_smmla(c13, w23_lo, x67_lo);
                c10 = neon_smmla(c10, w23_hi, x01_hi);
                c11 = neon_smmla(c11, w23_hi, x23_hi);
                c12 = neon_smmla(c12, w23_hi, x45_hi);
                c13 = neon_smmla(c13, w23_hi, x67_hi);

                let (w45_lo, w45_hi) = pack_pair_16(vld1q_s8(pw4.add(off)), vld1q_s8(pw5.add(off)));
                c20 = neon_smmla(c20, w45_lo, x01_lo);
                c21 = neon_smmla(c21, w45_lo, x23_lo);
                c22 = neon_smmla(c22, w45_lo, x45_lo);
                c23 = neon_smmla(c23, w45_lo, x67_lo);
                c20 = neon_smmla(c20, w45_hi, x01_hi);
                c21 = neon_smmla(c21, w45_hi, x23_hi);
                c22 = neon_smmla(c22, w45_hi, x45_hi);
                c23 = neon_smmla(c23, w45_hi, x67_hi);

                let (w67_lo, w67_hi) = pack_pair_16(vld1q_s8(pw6.add(off)), vld1q_s8(pw7.add(off)));
                c30 = neon_smmla(c30, w67_lo, x01_lo);
                c31 = neon_smmla(c31, w67_lo, x23_lo);
                c32 = neon_smmla(c32, w67_lo, x45_lo);
                c33 = neon_smmla(c33, w67_lo, x67_lo);
                c30 = neon_smmla(c30, w67_hi, x01_hi);
                c31 = neon_smmla(c31, w67_hi, x23_hi);
                c32 = neon_smmla(c32, w67_hi, x45_hi);
                c33 = neon_smmla(c33, w67_hi, x67_hi);

                off += 16;
            }
            if off + 8 <= len {
                let x01 = vcombine_s8(vld1_s8(px0.add(off)), vld1_s8(px1.add(off)));
                let x23 = vcombine_s8(vld1_s8(px2.add(off)), vld1_s8(px3.add(off)));
                let x45 = vcombine_s8(vld1_s8(px4.add(off)), vld1_s8(px5.add(off)));
                let x67 = vcombine_s8(vld1_s8(px6.add(off)), vld1_s8(px7.add(off)));

                let w01 = vcombine_s8(vld1_s8(pw0.add(off)), vld1_s8(pw1.add(off)));
                c00 = neon_smmla(c00, w01, x01);
                c01 = neon_smmla(c01, w01, x23);
                c02 = neon_smmla(c02, w01, x45);
                c03 = neon_smmla(c03, w01, x67);

                let w23 = vcombine_s8(vld1_s8(pw2.add(off)), vld1_s8(pw3.add(off)));
                c10 = neon_smmla(c10, w23, x01);
                c11 = neon_smmla(c11, w23, x23);
                c12 = neon_smmla(c12, w23, x45);
                c13 = neon_smmla(c13, w23, x67);

                let w45 = vcombine_s8(vld1_s8(pw4.add(off)), vld1_s8(pw5.add(off)));
                c20 = neon_smmla(c20, w45, x01);
                c21 = neon_smmla(c21, w45, x23);
                c22 = neon_smmla(c22, w45, x45);
                c23 = neon_smmla(c23, w45, x67);

                let w67 = vcombine_s8(vld1_s8(pw6.add(off)), vld1_s8(pw7.add(off)));
                c30 = neon_smmla(c30, w67, x01);
                c31 = neon_smmla(c31, w67, x23);
                c32 = neon_smmla(c32, w67, x45);
                c33 = neon_smmla(c33, w67, x67);

                off += 8;
            }

            let mut out = [[0i32; 8]; 8];
            let cs = [
                [c00, c01, c02, c03],
                [c10, c11, c12, c13],
                [c20, c21, c22, c23],
                [c30, c31, c32, c33],
            ];
            for rp in 0..4 {
                for tp in 0..4 {
                    vst1_s32(out[2 * rp][2 * tp..].as_mut_ptr(), vget_low_s32(cs[rp][tp]));
                    vst1_s32(
                        out[2 * rp + 1][2 * tp..].as_mut_ptr(),
                        vget_high_s32(cs[rp][tp]),
                    );
                }
            }
            if off < len {
                for r in 0..8 {
                    for t in 0..8 {
                        out[r][t] =
                            out[r][t].wrapping_add(dot_i8_scalar(&w[r][off..], &x[t][off..]));
                    }
                }
            }
            out
        }
    }

    #[inline]
    pub(super) fn dot4(w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8], b: &[i8]) -> [i32; 4] {
        #[cfg(target_feature = "dotprod")]
        {
            unsafe { dot4_dotprod(w0, w1, w2, w3, b) }
        }
        #[cfg(not(target_feature = "dotprod"))]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                unsafe { dot4_dotprod(w0, w1, w2, w3, b) }
            } else {
                [
                    dot_neon_baseline(w0, b),
                    dot_neon_baseline(w1, b),
                    dot_neon_baseline(w2, b),
                    dot_neon_baseline(w3, b),
                ]
            }
        }
    }

    #[inline]
    pub(super) fn dot4x2_signed_rhs127(
        w0: &[i8],
        w1: &[i8],
        w2: &[i8],
        w3: &[i8],
        x0: &[i8],
        x1: &[i8],
    ) -> [[i32; 2]; 4] {
        #[cfg(target_feature = "dotprod")]
        {
            unsafe { dot4x2_dotprod(w0, w1, w2, w3, x0, x1) }
        }
        #[cfg(not(target_feature = "dotprod"))]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                unsafe { dot4x2_dotprod(w0, w1, w2, w3, x0, x1) }
            } else {
                [
                    [dot_neon_baseline(w0, x0), dot_neon_baseline(w0, x1)],
                    [dot_neon_baseline(w1, x0), dot_neon_baseline(w1, x1)],
                    [dot_neon_baseline(w2, x0), dot_neon_baseline(w2, x1)],
                    [dot_neon_baseline(w3, x0), dot_neon_baseline(w3, x1)],
                ]
            }
        }
    }

    #[inline]
    pub(super) fn dot4x4_signed_rhs127(
        w0: &[i8],
        w1: &[i8],
        w2: &[i8],
        w3: &[i8],
        x0: &[i8],
        x1: &[i8],
        x2: &[i8],
        x3: &[i8],
    ) -> [[i32; 4]; 4] {
        #[cfg(target_feature = "dotprod")]
        {
            unsafe { dot4x4_dotprod(w0, w1, w2, w3, x0, x1, x2, x3) }
        }
        #[cfg(not(target_feature = "dotprod"))]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                unsafe { dot4x4_dotprod(w0, w1, w2, w3, x0, x1, x2, x3) }
            } else {
                let ws = [w0, w1, w2, w3];
                let xs = [x0, x1, x2, x3];
                let mut out = [[0i32; 4]; 4];
                for r in 0..4 {
                    for t in 0..4 {
                        out[r][t] = dot_neon_baseline(ws[r], xs[t]);
                    }
                }
                out
            }
        }
    }

    #[inline]
    pub(super) fn dot8x8_signed_rhs127(w: [&[i8]; 8], x: [&[i8]; 8]) -> [[i32; 8]; 8] {
        if has_i8mm() {
            return unsafe { dot8x8_i8mm(w, x) };
        }
        let a = dot4x4_signed_rhs127(w[0], w[1], w[2], w[3], x[0], x[1], x[2], x[3]);
        let b = dot4x4_signed_rhs127(w[0], w[1], w[2], w[3], x[4], x[5], x[6], x[7]);
        let c = dot4x4_signed_rhs127(w[4], w[5], w[6], w[7], x[0], x[1], x[2], x[3]);
        let d = dot4x4_signed_rhs127(w[4], w[5], w[6], w[7], x[4], x[5], x[6], x[7]);
        let mut out = [[0i32; 8]; 8];
        for r in 0..4 {
            for t in 0..4 {
                out[r][t] = a[r][t];
                out[r][t + 4] = b[r][t];
                out[r + 4][t] = c[r][t];
                out[r + 4][t + 4] = d[r][t];
            }
        }
        out
    }

    #[inline]
    pub(super) fn bag(acc: &mut [i32], row: &[i8]) {
        let (acc, acc_tail) = acc.as_chunks_mut::<16>();
        let (row, row_tail) = row.as_chunks::<16>();
        for (acc, row) in acc.iter_mut().zip(row) {
            // SAFETY: Each load and store fits in a complete 16-element chunk.
            // NEON permits vector loads and stores at these slice alignments.
            unsafe {
                let q = vld1q_s8(row.as_ptr());
                let low = vmovl_s8(vget_low_s8(q));
                let high = vmovl_high_s8(q);
                let ptr = acc.as_mut_ptr();
                let a = vaddw_s16(vld1q_s32(ptr), vget_low_s16(low));
                let b = vaddw_high_s16(vld1q_s32(ptr.add(4)), low);
                let c = vaddw_s16(vld1q_s32(ptr.add(8)), vget_low_s16(high));
                let d = vaddw_high_s16(vld1q_s32(ptr.add(12)), high);
                vst1q_s32(ptr, a);
                vst1q_s32(ptr.add(4), b);
                vst1q_s32(ptr.add(8), c);
                vst1q_s32(ptr.add(12), d);
            }
        }
        bag_sum_scalar(acc_tail, row_tail);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd {
    use super::{bag_sum_scalar, dot_i8_scalar};
    use core::arch::wasm32::*;

    #[inline]
    pub(super) fn dot(a: &[i8], b: &[i8]) -> i32 {
        let (a, a_tail) = a.as_chunks::<16>();
        let (b, b_tail) = b.as_chunks::<16>();
        let mut low = i32x4_splat(0);
        let mut high = i32x4_splat(0);
        for (a, b) in a.iter().zip(b) {
            // SAFETY: v128_load reads 16 bytes and allows unaligned addresses.
            let (a, b) = unsafe { (v128_load(a.as_ptr().cast()), v128_load(b.as_ptr().cast())) };
            low = i32x4_add(
                low,
                i32x4_dot_i16x8(i16x8_extend_low_i8x16(a), i16x8_extend_low_i8x16(b)),
            );
            high = i32x4_add(
                high,
                i32x4_dot_i16x8(i16x8_extend_high_i8x16(a), i16x8_extend_high_i8x16(b)),
            );
        }
        let sum = i32x4_add(low, high);
        let mut dot = dot_i8_scalar(a_tail, b_tail);
        dot = dot.wrapping_add(i32x4_extract_lane::<0>(sum));
        dot = dot.wrapping_add(i32x4_extract_lane::<1>(sum));
        dot = dot.wrapping_add(i32x4_extract_lane::<2>(sum));
        dot.wrapping_add(i32x4_extract_lane::<3>(sum))
    }

    #[inline]
    pub(super) fn bag(acc: &mut [i32], row: &[i8]) {
        let (acc, acc_tail) = acc.as_chunks_mut::<16>();
        let (row, row_tail) = row.as_chunks::<16>();
        for (acc, row) in acc.iter_mut().zip(row) {
            // SAFETY: v128_load/store allow unaligned addresses. Each access
            // reads or writes only within its complete 16-element chunk.
            unsafe {
                let q = v128_load(row.as_ptr().cast());
                let low = i16x8_extend_low_i8x16(q);
                let high = i16x8_extend_high_i8x16(q);
                let widened = [
                    i32x4_extend_low_i16x8(low),
                    i32x4_extend_high_i16x8(low),
                    i32x4_extend_low_i16x8(high),
                    i32x4_extend_high_i16x8(high),
                ];
                for (acc, q) in acc.as_chunks_mut::<4>().0.iter_mut().zip(widened) {
                    let ptr = acc.as_mut_ptr().cast();
                    v128_store(ptr, i32x4_add(v128_load(ptr), q));
                }
            }
        }
        bag_sum_scalar(acc_tail, row_tail);
    }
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
    pub fn load_for(bytes: &[u8], expected_rules: impl Into<ModelRules>) -> IhbnResult<Self> {
        let expected_rules = expected_rules.into();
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
        if !(1..=4).contains(&model_kind) {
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
        let desc_count = ru32(bytes, 20) as usize;
        let arch_ok = match model_kind {
            MODEL_KIND_PLAY => {
                (arch_id == ARCH_ID_PLAY_V1 && desc_count == 5)
                    || ((arch_id == ARCH_ID_PLAY_V2 || arch_id == ARCH_ID_PLAY_V3)
                        && desc_count == 6)
                    || (arch_id == ARCH_ID_PLAY_V4 && (desc_count == 10 || desc_count == 11))
            }
            MODEL_KIND_PASS => {
                (arch_id == ARCH_ID_PASS_V3 && desc_count == 5)
                    || (arch_id == ARCH_ID_PASS_V4 && (desc_count == 5 || desc_count == 8))
            }
            MODEL_KIND_PLAY_TRANSFORMER => {
                (arch_id == ARCH_ID_PLAY_V4_TRANSFORMER && desc_count >= 17)
                    || (arch_id == ARCH_ID_PLAY_V4C_AXIAL && desc_count >= 20)
            }
            _ => arch_id == 0x0001_0000u32 + model_kind as u32,
        };
        if !arch_ok {
            return err(format!(
                "arch-id mismatch: kind={model_kind} arch={arch_id:#x} descs={desc_count}"
            ));
        }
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
            if rows == 0 || cols == 0 || rows > 20_000_000 || cols > 20_000_000 {
                return err("implausible descriptor shape");
            }
            let (scale_len, bias_len) = match op {
                OP_EMBED_BAG | OP_AFFINE => {
                    let expect_q = rows
                        .checked_mul(cols)
                        .ok_or_else(|| IhbnError("shape overflow".into()))?;
                    if q_len != expect_q {
                        return err(format!("q_len {q_len} != rows*cols {expect_q}"));
                    }
                    let vec_len_elems = if op == OP_EMBED_BAG { cols } else { rows };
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
                    for k in 0..vec_len_elems {
                        let s = rf32(bytes, scale_offset + k * 4);
                        if !s.is_finite() || s <= 0.0 {
                            return err(format!(
                                "descriptor {i} scale[{k}]={s} not positive finite"
                            ));
                        }
                        let b = rf32(bytes, bias_offset + k * 4);
                        if !b.is_finite() {
                            return err(format!("descriptor {i} bias[{k}]={b} not finite"));
                        }
                    }
                    (expect_sb, expect_sb)
                }
                OP_RMSNORM => {
                    if rows != 1 {
                        return err(format!("descriptor {i} OP_RMSNORM rows {rows} != 1"));
                    }
                    if q_offset != 0 || q_len != 0 {
                        return err(format!(
                            "descriptor {i} OP_RMSNORM must have q_offset=0, q_len=0"
                        ));
                    }
                    let expect_scale = 4usize; // single f32 eps
                    let expect_bias = cols
                        .checked_mul(4)
                        .ok_or_else(|| IhbnError("shape overflow".into()))?;
                    for (name, off, len) in [
                        ("scale", scale_offset, expect_scale),
                        ("bias", bias_offset, expect_bias),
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
                    let eps = rf32(bytes, scale_offset);
                    if !eps.is_finite() || eps <= 0.0 {
                        return err(format!(
                            "descriptor {i} OP_RMSNORM eps={eps} not positive finite"
                        ));
                    }
                    for k in 0..cols {
                        let w = rf32(bytes, bias_offset + k * 4);
                        if !w.is_finite() {
                            return err(format!("descriptor {i} rmsnorm weight[{k}]={w} not finite"));
                        }
                    }
                    (expect_scale, expect_bias)
                }
                OP_META_U32 => {
                    if rows != 1 || cols > 1024 {
                        return err(format!(
                            "descriptor {i} OP_META_U32 invalid shape {rows}x{cols}"
                        ));
                    }
                    let expect_q = cols
                        .checked_mul(4)
                        .ok_or_else(|| IhbnError("shape overflow".into()))?;
                    if q_len != expect_q || scale_offset != 0 || bias_offset != 0 {
                        return err(format!(
                            "descriptor {i} OP_META_U32 invalid payload offsets/len"
                        ));
                    }
                    if q_offset % 16 != 0 {
                        return err(format!(
                            "descriptor {i} meta q_offset {q_offset} not 16-byte aligned"
                        ));
                    }
                    let end = q_offset
                        .checked_add(q_len)
                        .ok_or_else(|| IhbnError("payload overflow".into()))?;
                    if end > bytes.len() {
                        return err(format!("descriptor {i} meta payload overruns file"));
                    }
                    intervals.push((q_offset, end));
                    (0, 0)
                }
                OP_F32_TENSOR => {
                    let count = rows
                        .checked_mul(cols)
                        .ok_or_else(|| IhbnError("shape overflow".into()))?;
                    if count == 0 || count > 1_000_000 {
                        return err(format!(
                            "descriptor {i} OP_F32_TENSOR invalid shape {rows}x{cols}"
                        ));
                    }
                    if q_offset != 0 || q_len != 0 || scale_offset != 0 {
                        return err(format!(
                            "descriptor {i} OP_F32_TENSOR must have q_offset=0, q_len=0, scale_offset=0"
                        ));
                    }
                    let expect_bias = count
                        .checked_mul(4)
                        .ok_or_else(|| IhbnError("shape overflow".into()))?;
                    if bias_offset % 16 != 0 {
                        return err(format!(
                            "descriptor {i} f32_tensor bias_offset {bias_offset} not 16-byte aligned"
                        ));
                    }
                    let end = bias_offset
                        .checked_add(expect_bias)
                        .ok_or_else(|| IhbnError("payload overflow".into()))?;
                    if end > bytes.len() {
                        return err(format!("descriptor {i} f32_tensor payload overruns file"));
                    }
                    for k in 0..count {
                        let v = rf32(bytes, bias_offset + k * 4);
                        if !v.is_finite() {
                            return err(format!(
                                "descriptor {i} f32_tensor[{k}]={v} not finite"
                            ));
                        }
                    }
                    intervals.push((bias_offset, end));
                    (0, expect_bias)
                }
                _ => return err(format!("unsupported op {op}")),
            };
            descriptors.push(Descriptor {
                id,
                op,
                rows,
                cols,
                q_offset,
                scale_offset,
                bias_offset,
                q_len,
                scale_len,
                bias_len,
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
    #[inline]
    pub(crate) fn scale(&self, d: &Descriptor, k: usize) -> f32 {
        rf32(&self.data, d.scale_offset + k * 4)
    }
    #[inline]
    pub(crate) fn bias(&self, d: &Descriptor, k: usize) -> f32 {
        rf32(&self.data, d.bias_offset + k * 4)
    }
    #[inline]
    pub(crate) fn q_row(&self, d: &Descriptor, row: usize) -> &[i8] {
        let start = d.q_offset + row * d.cols;
        let bytes = &self.data[start..start + d.cols];
        // SAFETY: i8 and u8 have the same layout and all bit patterns are valid.
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len()) }
    }
    /// Read little-endian `u32` metadata array from an `OP_META_U32` descriptor.
    pub fn meta_u32(&self, desc_id: usize) -> IhbnResult<Vec<u32>> {
        let d = self.descriptor(desc_id)?;
        if d.op != OP_META_U32 {
            return err("descriptor is not OP_META_U32");
        }
        Ok((0..d.cols)
            .map(|k| ru32(&self.data, d.q_offset + k * 4))
            .collect())
    }
    /// Read little-endian row-major `f32` tensor payload from an `OP_F32_TENSOR` descriptor.
    pub fn f32_tensor(&self, desc_id: usize) -> IhbnResult<Vec<f32>> {
        let d = self.descriptor(desc_id)?;
        if d.op != OP_F32_TENSOR {
            return err("descriptor is not OP_F32_TENSOR");
        }
        let count = d.rows * d.cols;
        Ok((0..count)
            .map(|k| rf32(&self.data, d.bias_offset + k * 4))
            .collect())
    }
    /// Zero-allocation RMSNorm using an `OP_RMSNORM` descriptor:
    /// `dst[k] = src[k] * inv_rms * weight[k]`, where `inv_rms = (mean(src^2) + eps).sqrt().recip()`.
    #[inline]
    pub fn rmsnorm_into(&self, desc_id: usize, src: &[f32], dst: &mut [f32]) -> IhbnResult<()> {
        let d = self.descriptor(desc_id)?;
        if d.op != OP_RMSNORM || src.len() != d.cols || dst.len() != d.cols {
            return err("rmsnorm descriptor/buffer mismatch");
        }
        let eps = self.scale(d, 0);
        let mut sum_sq = 0.0f32;
        for &v in src {
            sum_sq += v * v;
        }
        let inv_rms = (sum_sq / (d.cols as f32) + eps).sqrt().recip();
        for k in 0..d.cols {
            dst[k] = src[k] * inv_rms * self.bias(d, k);
        }
        Ok(())
    }
    /// Add dequantized row `row` of an `OP_EMBED_BAG` table (`q[row, c] * scale[c]`) into `dst`.
    /// Does NOT add `bias` (used for factorized Transformer embeddings where `bias == 0`).
    #[inline]
    pub(crate) fn embedding_row_add_scaled(&self, d: &Descriptor, row: usize, dst: &mut [f32]) {
        debug_assert_eq!(d.op, OP_EMBED_BAG);
        debug_assert_eq!(dst.len(), d.cols);
        debug_assert!(row < d.rows);
        let qr = self.q_row(d, row);
        for c in 0..d.cols {
            dst[c] += (qr[c] as f32) * self.scale(d, c);
        }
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
            bag_accumulate_i32(acc, self.q_row(d, row));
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
        Ok(self
            .q_row(&d, row)
            .iter()
            .zip(qx)
            .map(|(&w, &x)| i64::from(w) * i64::from(x))
            .sum())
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
        Ok(self.affine_q(&d, &quantize_input(input)))
    }
    fn affine_q(&self, d: &Descriptor, qx: &[i8]) -> Vec<f32> {
        (0..d.rows).map(|row| self.affine_row(d, row, qx)).collect()
    }
    #[inline]
    fn affine_row(&self, d: &Descriptor, row: usize, qx: &[i8]) -> f32 {
        // The loader also accepts non-network shapes. Widen the partial sums
        // so rows larger than the largest safe i32 dot retain i64 precision.
        const MAX_DOT_COLS: usize = (i32::MAX / (128 * 128)) as usize;
        let dot: i64 = if qx.len() <= MAX_DOT_COLS {
            i64::from(dot_i8(self.q_row(d, row), qx))
        } else {
            self.q_row(d, row)
                .chunks(MAX_DOT_COLS)
                .zip(qx.chunks(MAX_DOT_COLS))
                .map(|(w, x)| i64::from(dot_i8(w, x)))
                .sum()
        };
        self.bias(d, row) + dot as f32 * self.scale(d, row) / 127.0
    }

    /// Zero-allocation quantized embedding bag -> CReLU -> `i8` quantized output.
    /// Avoids intermediate `Vec<i32>` and `Vec<f32>` allocations on the hot path.
    pub fn embedding_bag_crelu_quantized_into(
        &self,
        desc_id: usize,
        indices: &[usize],
        acc_buf: &mut [i32],
        q_out: &mut [i8],
    ) -> IhbnResult<()> {
        let d = self.descriptor(desc_id)?.clone();
        if d.op != OP_EMBED_BAG || acc_buf.len() != d.cols || q_out.len() != d.cols {
            return err("embedding bag buffer mismatch");
        }
        acc_buf.fill(0);
        self.embedding_bag_accum_into(&d, indices, acc_buf)?;
        for c in 0..d.cols {
            let act = crelu(self.bias(&d, c) + acc_buf[c] as f32 * self.scale(&d, c));
            q_out[c] = quantize_activation(act) as i8;
        }
        Ok(())
    }

    #[inline]
    fn affine_row_nonneg(&self, d: &Descriptor, row: usize, qx: &[i8]) -> f32 {
        const MAX_DOT_COLS: usize = (i32::MAX / (128 * 128)) as usize;
        let dot: i64 = if qx.len() <= MAX_DOT_COLS {
            i64::from(dot_i8_nonneg_rhs(self.q_row(d, row), qx))
        } else {
            self.q_row(d, row)
                .chunks(MAX_DOT_COLS)
                .zip(qx.chunks(MAX_DOT_COLS))
                .map(|(w, x)| i64::from(dot_i8_nonneg_rhs(w, x)))
                .sum()
        };
        self.bias(d, row) + dot as f32 * self.scale(d, row) / 127.0
    }

    /// Zero-allocation pre-quantized affine -> CReLU -> `i8` quantized output.
    pub fn affine_crelu_quantized_into(
        &self,
        desc_id: usize,
        qx: &[i8],
        q_out: &mut [i8],
    ) -> IhbnResult<()> {
        const MAX_DOT_COLS: usize = (i32::MAX / (128 * 128)) as usize;
        let d = self.descriptor(desc_id)?.clone();
        if d.op != OP_AFFINE || qx.len() != d.cols || q_out.len() != d.rows {
            return err("affine buffer mismatch");
        }
        let nonneg = qx.iter().all(|&v| v >= 0);
        if qx.len() <= MAX_DOT_COLS {
            let mut row = 0;
            while row + 4 <= d.rows {
                let dots = if nonneg {
                    dot4_i8_nonneg_rhs(
                        self.q_row(&d, row),
                        self.q_row(&d, row + 1),
                        self.q_row(&d, row + 2),
                        self.q_row(&d, row + 3),
                        qx,
                    )
                } else {
                    dot4_i8(
                        self.q_row(&d, row),
                        self.q_row(&d, row + 1),
                        self.q_row(&d, row + 2),
                        self.q_row(&d, row + 3),
                        qx,
                    )
                };
                for k in 0..4 {
                    let r = row + k;
                    let val = self.bias(&d, r) + dots[k] as f32 * self.scale(&d, r) / 127.0;
                    q_out[r] = quantize_activation(crelu(val)) as i8;
                }
                row += 4;
            }
            for r in row..d.rows {
                let act = crelu(if nonneg {
                    self.affine_row_nonneg(&d, r, qx)
                } else {
                    self.affine_row(&d, r, qx)
                });
                q_out[r] = quantize_activation(act) as i8;
            }
        } else if nonneg {
            for row in 0..d.rows {
                let act = crelu(self.affine_row_nonneg(&d, row, qx));
                q_out[row] = quantize_activation(act) as i8;
            }
        } else {
            for row in 0..d.rows {
                let act = crelu(self.affine_row(&d, row, qx));
                q_out[row] = quantize_activation(act) as i8;
            }
        }
        Ok(())
    }

    /// Zero-allocation pre-quantized affine into caller-provided `f32` slice.
    pub fn affine_q_into(&self, desc_id: usize, qx: &[i8], out: &mut [f32]) -> IhbnResult<()> {
        const MAX_DOT_COLS: usize = (i32::MAX / (128 * 128)) as usize;
        let d = self.descriptor(desc_id)?.clone();
        if d.op != OP_AFFINE || qx.len() != d.cols || out.len() != d.rows {
            return err("affine output buffer mismatch");
        }
        let nonneg = qx.iter().all(|&v| v >= 0);
        if qx.len() <= MAX_DOT_COLS {
            let mut row = 0;
            while row + 4 <= d.rows {
                let dots = if nonneg {
                    dot4_i8_nonneg_rhs(
                        self.q_row(&d, row),
                        self.q_row(&d, row + 1),
                        self.q_row(&d, row + 2),
                        self.q_row(&d, row + 3),
                        qx,
                    )
                } else {
                    dot4_i8(
                        self.q_row(&d, row),
                        self.q_row(&d, row + 1),
                        self.q_row(&d, row + 2),
                        self.q_row(&d, row + 3),
                        qx,
                    )
                };
                for k in 0..4 {
                    let r = row + k;
                    out[r] = self.bias(&d, r) + dots[k] as f32 * self.scale(&d, r) / 127.0;
                }
                row += 4;
            }
            for r in row..d.rows {
                out[r] = if nonneg {
                    self.affine_row_nonneg(&d, r, qx)
                } else {
                    self.affine_row(&d, r, qx)
                };
            }
        } else if nonneg {
            for (row, slot) in out.iter_mut().enumerate() {
                *slot = self.affine_row_nonneg(&d, row, qx);
            }
        } else {
            for (row, slot) in out.iter_mut().enumerate() {
                *slot = self.affine_row(&d, row, qx);
            }
        }
        Ok(())
    }
    /// Zero-allocation pre-quantized affine computing ONLY rows set in `row_mask` (up to 64 rows).
    pub fn affine_q_mask_into(
        &self,
        desc_id: usize,
        qx: &[i8],
        row_mask: u64,
        out: &mut [f32],
    ) -> IhbnResult<()> {
        let d = self.descriptor(desc_id)?.clone();
        if d.op != OP_AFFINE || qx.len() != d.cols || out.len() != d.rows {
            return err("affine output buffer mismatch");
        }
        let nonneg = qx.iter().all(|&v| v >= 0);
        let mut m = row_mask;
        while m != 0 {
            let row = m.trailing_zeros() as usize;
            m &= m - 1;
            if row < d.rows {
                out[row] = if nonneg {
                    self.affine_row_nonneg(&d, row, qx)
                } else {
                    self.affine_row(&d, row, qx)
                };
            }
        }
        Ok(())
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
        let qx = quantize_input(input);
        let mut out = Vec::with_capacity(rows.len());
        for &row in rows {
            if row >= d.rows {
                return err("affine shape mismatch");
            }
            out.push(self.affine_row(&d, row, &qx));
        }
        Ok(out)
    }

    /// Zero-allocation pre-quantized gathered-row affine (pass pair head).
    /// Uses 4-row SIMD register blocking (`dot4_i8_nonneg_rhs` / `dot4_i8`), bit-exact with `affine_gather_rows`.
    pub fn affine_gather_rows_q_into(
        &self,
        desc_id: usize,
        qx: &[i8],
        rows: &[usize],
        out: &mut [f32],
    ) -> IhbnResult<()> {
        const MAX_DOT_COLS: usize = (i32::MAX / (128 * 128)) as usize;
        let d = self.descriptor(desc_id)?.clone();
        if d.op != OP_AFFINE || qx.len() != d.cols || out.len() != rows.len() {
            return err("affine gather buffer mismatch");
        }
        for &r in rows {
            if r >= d.rows {
                return err("affine shape mismatch");
            }
        }
        let nonneg = qx.iter().all(|&v| v >= 0);
        if qx.len() <= MAX_DOT_COLS {
            let mut i = 0usize;
            while i + 4 <= rows.len() {
                let r0 = rows[i];
                let r1 = rows[i + 1];
                let r2 = rows[i + 2];
                let r3 = rows[i + 3];
                let dots = if nonneg {
                    dot4_i8_nonneg_rhs(
                        self.q_row(&d, r0),
                        self.q_row(&d, r1),
                        self.q_row(&d, r2),
                        self.q_row(&d, r3),
                        qx,
                    )
                } else {
                    dot4_i8(
                        self.q_row(&d, r0),
                        self.q_row(&d, r1),
                        self.q_row(&d, r2),
                        self.q_row(&d, r3),
                        qx,
                    )
                };
                out[i] = self.bias(&d, r0) + dots[0] as f32 * self.scale(&d, r0) / 127.0;
                out[i + 1] = self.bias(&d, r1) + dots[1] as f32 * self.scale(&d, r1) / 127.0;
                out[i + 2] = self.bias(&d, r2) + dots[2] as f32 * self.scale(&d, r2) / 127.0;
                out[i + 3] = self.bias(&d, r3) + dots[3] as f32 * self.scale(&d, r3) / 127.0;
                i += 4;
            }
            while i < rows.len() {
                let r = rows[i];
                out[i] = if nonneg {
                    self.affine_row_nonneg(&d, r, qx)
                } else {
                    self.affine_row(&d, r, qx)
                };
                i += 1;
            }
        } else if nonneg {
            for (slot, &r) in out.iter_mut().zip(rows.iter()) {
                *slot = self.affine_row_nonneg(&d, r, qx);
            }
        } else {
            for (slot, &r) in out.iter_mut().zip(rows.iter()) {
                *slot = self.affine_row(&d, r, qx);
            }
        }
        Ok(())
    }

    /// Check the canonical bag and the shape of all three affine layers.
    pub fn validate_belief(&self) -> IhbnResult<()> {
        if self.model_kind != MODEL_KIND_BELIEF || ModelRules::from_u32(self.rules_id).is_none() {
            return err("expected a belief model with a supported rules ID");
        }
        let expected = [
            (OP_EMBED_BAG, crate::ml::obs::BELIEF_BAG_ROWS, 64),
            (OP_AFFINE, 192, 64),
            (OP_AFFINE, 128, 192),
            (OP_AFFINE, 156, 128),
        ];
        if self.descriptors.len() != expected.len()
            || self
                .descriptors
                .iter()
                .zip(expected)
                .any(|(d, shape)| (d.op, d.rows, d.cols) != shape)
        {
            return err("invalid canonical belief descriptor shapes");
        }
        Ok(())
    }

    /// Zero-allocation 156 finite log-potentials in card-major, relative-opponent order.
    pub fn belief_logits_into(&self, indices: &[usize], out: &mut [f32; 156]) -> IhbnResult<()> {
        if self.model_kind != MODEL_KIND_BELIEF {
            return err("model is not a belief model");
        }
        let bag = self.descriptor(0)?;
        let l1 = self.descriptor(1)?;
        let l2 = self.descriptor(2)?;
        let head = self.descriptor(3)?;
        if bag.op != OP_EMBED_BAG
            || bag.cols != 64
            || l1.op != OP_AFFINE
            || l1.rows != 192
            || l1.cols != 64
            || l2.op != OP_AFFINE
            || l2.rows != 128
            || l2.cols != 192
            || head.op != OP_AFFINE
            || head.rows != 156
            || head.cols != 128
        {
            return err("belief descriptor shape mismatch");
        }
        let mut acc = [0i32; 64];
        let mut q1 = [0i8; 64];
        let mut q2 = [0i8; 192];
        let mut q3 = [0i8; 128];
        self.embedding_bag_crelu_quantized_into(0, indices, &mut acc, &mut q1)?;
        self.affine_crelu_quantized_into(1, &q1, &mut q2)?;
        self.affine_crelu_quantized_into(2, &q2, &mut q3)?;
        self.affine_q_into(3, &q3, out)?;
        if out.iter().any(|x| !x.is_finite()) {
            return err("belief logits contained non-finite values");
        }
        Ok(())
    }

    /// Compute 156 finite log-potentials in card-major, relative-opponent order.
    pub fn belief_logits(&self, indices: &[usize]) -> IhbnResult<Vec<f32>> {
        let mut out = [0.0f32; 156];
        self.belief_logits_into(indices, &mut out)?;
        Ok(out.to_vec())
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
        let q1 = quantize_input(&bag_act);
        let h1_raw = self.affine_q(&l1, &q1);
        let h1: Vec<f32> = h1_raw.iter().map(|&x| crelu(x)).collect();
        let q2 = quantize_input(&h1);
        let h2_raw = self.affine_q(&l2, &q2);
        let h2: Vec<f32> = h2_raw.iter().map(|&x| crelu(x)).collect();
        let q3 = quantize_input(&h2);
        let logits = self.affine_q(&head, &q3);
        if logits.iter().any(|x| !x.is_finite()) {
            return err("non-finite belief logits");
        }
        Ok(BeliefForward {
            bag_accum,
            bag_activation: bag_act,
            q_bag: q1.into_iter().map(i32::from).collect(),
            h1_raw,
            h1,
            q_h1: q2.into_iter().map(i32::from).collect(),
            h2_raw,
            h2,
            q_h2: q3.into_iter().map(i32::from).collect(),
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

/// Descriptor specification for [`write_ihbn_bytes`].
#[derive(Clone, Debug)]
pub enum IhbnWriteDesc {
    EmbedBag {
        rows: usize,
        cols: usize,
        q: Vec<i8>,
        scales: Vec<f32>,
        biases: Vec<f32>,
    },
    Affine {
        rows: usize,
        cols: usize,
        q: Vec<i8>,
        scales: Vec<f32>,
        biases: Vec<f32>,
    },
    RmsNorm {
        dim: usize,
        eps: f32,
        weights: Vec<f32>,
    },
    MetaU32 {
        values: Vec<u32>,
    },
    F32Tensor {
        rows: usize,
        cols: usize,
        values: Vec<f32>,
    },
}

/// Serialize descriptors into a canonical 16-byte-aligned `.ihbn` container with IEEE CRC-32.
/// Supports `OP_EMBED_BAG` (1), `OP_AFFINE` (2), `OP_RMSNORM` (3), `OP_META_U32` (4), and `OP_F32_TENSOR` (5).
pub fn write_ihbn_bytes(
    model_kind: u8,
    rules_id: u32,
    arch_id: u32,
    descs: &[IhbnWriteDesc],
) -> IhbnResult<Vec<u8>> {
    let align16 = |x: usize| (x + 15) & !15;
    let ndesc = descs.len();
    let mut cursor = HEADER_LEN + ndesc * DESCRIPTOR_LEN;
    struct DescMeta {
        op: u8,
        rows: usize,
        cols: usize,
        q_off: usize,
        s_off: usize,
        b_off: usize,
        q_len: usize,
    }
    let mut metas: Vec<DescMeta> = Vec::with_capacity(ndesc);
    let mut chunks: Vec<(usize, Vec<u8>)> = Vec::new();
    for (i, d) in descs.iter().enumerate() {
        match d {
            IhbnWriteDesc::EmbedBag {
                rows,
                cols,
                q,
                scales,
                biases,
            } => {
                if q.len() != rows * cols || scales.len() != *cols || biases.len() != *cols {
                    return err(format!("desc {i}: embed bag shape mismatch"));
                }
                let qb: Vec<u8> = q.iter().map(|&v| v as u8).collect();
                let sb: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
                let bb: Vec<u8> = biases.iter().flat_map(|v| v.to_le_bytes()).collect();
                cursor = align16(cursor);
                let q_off = cursor;
                cursor += qb.len();
                chunks.push((q_off, qb));
                cursor = align16(cursor);
                let s_off = cursor;
                cursor += sb.len();
                chunks.push((s_off, sb));
                cursor = align16(cursor);
                let b_off = cursor;
                cursor += bb.len();
                chunks.push((b_off, bb));
                metas.push(DescMeta {
                    op: OP_EMBED_BAG,
                    rows: *rows,
                    cols: *cols,
                    q_off,
                    s_off,
                    b_off,
                    q_len: rows * cols,
                });
            }
            IhbnWriteDesc::Affine {
                rows,
                cols,
                q,
                scales,
                biases,
            } => {
                if q.len() != rows * cols || scales.len() != *rows || biases.len() != *rows {
                    return err(format!("desc {i}: affine shape mismatch"));
                }
                let qb: Vec<u8> = q.iter().map(|&v| v as u8).collect();
                let sb: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
                let bb: Vec<u8> = biases.iter().flat_map(|v| v.to_le_bytes()).collect();
                cursor = align16(cursor);
                let q_off = cursor;
                cursor += qb.len();
                chunks.push((q_off, qb));
                cursor = align16(cursor);
                let s_off = cursor;
                cursor += sb.len();
                chunks.push((s_off, sb));
                cursor = align16(cursor);
                let b_off = cursor;
                cursor += bb.len();
                chunks.push((b_off, bb));
                metas.push(DescMeta {
                    op: OP_AFFINE,
                    rows: *rows,
                    cols: *cols,
                    q_off,
                    s_off,
                    b_off,
                    q_len: rows * cols,
                });
            }
            IhbnWriteDesc::RmsNorm { dim, eps, weights } => {
                if *dim == 0 || weights.len() != *dim {
                    return err(format!("desc {i}: rmsnorm shape mismatch"));
                }
                let sb = eps.to_le_bytes().to_vec();
                let bb: Vec<u8> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
                cursor = align16(cursor);
                let s_off = cursor;
                cursor += sb.len();
                chunks.push((s_off, sb));
                cursor = align16(cursor);
                let b_off = cursor;
                cursor += bb.len();
                chunks.push((b_off, bb));
                metas.push(DescMeta {
                    op: OP_RMSNORM,
                    rows: 1,
                    cols: *dim,
                    q_off: 0,
                    s_off,
                    b_off,
                    q_len: 0,
                });
            }
            IhbnWriteDesc::MetaU32 { values } => {
                if values.is_empty() {
                    return err(format!("desc {i}: empty meta"));
                }
                let qb: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                let q_len = qb.len();
                cursor = align16(cursor);
                let q_off = cursor;
                cursor += q_len;
                chunks.push((q_off, qb));
                metas.push(DescMeta {
                    op: OP_META_U32,
                    rows: 1,
                    cols: values.len(),
                    q_off,
                    s_off: 0,
                    b_off: 0,
                    q_len,
                });
            }
            IhbnWriteDesc::F32Tensor { rows, cols, values } => {
                if *rows == 0 || *cols == 0 || values.len() != rows * cols {
                    return err(format!("desc {i}: f32_tensor shape mismatch"));
                }
                let bb: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                cursor = align16(cursor);
                let b_off = cursor;
                cursor += bb.len();
                chunks.push((b_off, bb));
                metas.push(DescMeta {
                    op: OP_F32_TENSOR,
                    rows: *rows,
                    cols: *cols,
                    q_off: 0,
                    s_off: 0,
                    b_off,
                    q_len: 0,
                });
            }
        }
    }
    let total = cursor;
    let mut file = vec![0u8; total];
    file[0..4].copy_from_slice(b"IHBN");
    file[4..6].copy_from_slice(&IHBN_VERSION.to_le_bytes());
    file[6] = model_kind;
    file[7] = IHBN_QUANT;
    file[8..12].copy_from_slice(&OBS_SCHEMA.to_le_bytes());
    file[12..16].copy_from_slice(&rules_id.to_le_bytes());
    file[16..20].copy_from_slice(&arch_id.to_le_bytes());
    file[20..24].copy_from_slice(&(ndesc as u32).to_le_bytes());
    file[24..28].copy_from_slice(&(total as u32).to_le_bytes());
    for (i, m) in metas.iter().enumerate() {
        let o = HEADER_LEN + i * DESCRIPTOR_LEN;
        file[o..o + 2].copy_from_slice(&(i as u16).to_le_bytes());
        file[o + 2] = m.op;
        file[o + 3] = 0;
        file[o + 4..o + 8].copy_from_slice(&(m.rows as u32).to_le_bytes());
        file[o + 8..o + 12].copy_from_slice(&(m.cols as u32).to_le_bytes());
        file[o + 12..o + 16].copy_from_slice(&(m.q_off as u32).to_le_bytes());
        file[o + 16..o + 20].copy_from_slice(&(m.s_off as u32).to_le_bytes());
        file[o + 20..o + 24].copy_from_slice(&(m.b_off as u32).to_le_bytes());
        file[o + 24..o + 28].copy_from_slice(&(m.q_len as u32).to_le_bytes());
        file[o + 28..o + 32].copy_from_slice(&0u32.to_le_bytes());
    }
    for (off, chunk) in &chunks {
        file[*off..off + chunk.len()].copy_from_slice(chunk);
    }
    let crc = crc32_ieee(&file[HEADER_LEN..]);
    file[28..32].copy_from_slice(&crc.to_le_bytes());
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngCore, SeedableRng, rngs::SmallRng};

    #[test]
    fn integer_kernel_parity() {
        let mut rng = SmallRng::seed_from_u64(0x1_48_42_4e);
        for case in 0..5_000 {
            let len = 1 + case % 512;
            let a_start = 1 + (rng.next_u32() % 15) as usize;
            let b_start = 1 + (rng.next_u32() % 15) as usize;
            let acc_start = 1 + (rng.next_u32() % 3) as usize;
            let mut a = [0; 528];
            let mut b = [0; 528];
            let mut acc = [0; 516];
            let a = &mut a[a_start..a_start + len];
            let b = &mut b[b_start..b_start + len];
            for (i, ((a, b), acc)) in a
                .iter_mut()
                .zip(b.iter_mut())
                .zip(&mut acc[acc_start..acc_start + len])
                .enumerate()
            {
                (*a, *b, *acc) = match (case + i) % 16 {
                    0 => (-128, -128, i32::MIN),
                    1 => (-127, 127, i32::MAX),
                    2 => (127, -128, i32::MIN),
                    _ => (
                        rng.next_u32() as i8,
                        rng.next_u32() as i8,
                        rng.next_u32() as i32,
                    ),
                };
            }
            assert_eq!(dot_i8(a, b), dot_i8_scalar(a, b), "dot case {case} ({len})");

            let mut expected = acc;
            bag_sum_scalar(&mut expected[acc_start..acc_start + len], b);
            bag_accumulate_i32(&mut acc[acc_start..acc_start + len], b);
            assert_eq!(acc, expected, "bag case {case} ({len})");
        }
        let min = [i8::MIN; 512];
        assert_eq!(dot_i8(&min, &min), dot_i8_scalar(&min, &min));
        assert_eq!(dot_i8(&[], &[]), 0);
        bag_accumulate_i32(&mut [], &[]);
    }

    #[test]
    fn gathered_affine_matches_full_affine() {
        let model =
            IhbnModel::load(include_bytes!("../../tests/fixtures/v5_belief_golden.ihbn")).unwrap();
        let input = std::array::from_fn::<_, 64, _>(|i| i as f32 / 63.0);
        let dense = model.affine(1, &input).unwrap();
        let rows = [191, 0, 17, 191];
        assert_eq!(
            model.affine_gather_rows(1, &input, &rows).unwrap(),
            rows.map(|row| dense[row]),
        );
        assert!(model.affine_gather_rows(1, &input, &[192]).is_err());
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    #[ignore = "release microbenchmark"]
    fn simd_microbenchmark() {
        use std::{hint::black_box, time::Instant};

        fn compare(
            name: &str,
            ops_per_batch: usize,
            mut scalar: impl FnMut(),
            mut neon: impl FnMut(),
        ) {
            const BATCHES: usize = 50_000;
            fn measure(run: &mut impl FnMut(), ops_per_batch: usize) -> f64 {
                let start = Instant::now();
                for _ in 0..BATCHES {
                    run();
                }
                start.elapsed().as_secs_f64() * 1e9 / (BATCHES * ops_per_batch) as f64
            }
            for _ in 0..1_000 {
                scalar();
                neon();
            }
            let mut scalar_ns = [0.0; 5];
            let mut neon_ns = [0.0; 5];
            for (sample, (scalar_ns, neon_ns)) in scalar_ns.iter_mut().zip(&mut neon_ns).enumerate()
            {
                if sample % 2 == 0 {
                    *scalar_ns = measure(&mut scalar, ops_per_batch);
                    *neon_ns = measure(&mut neon, ops_per_batch);
                } else {
                    *neon_ns = measure(&mut neon, ops_per_batch);
                    *scalar_ns = measure(&mut scalar, ops_per_batch);
                }
            }
            scalar_ns.sort_by(f64::total_cmp);
            neon_ns.sort_by(f64::total_cmp);
            let (scalar, neon) = (scalar_ns[2], neon_ns[2]);
            println!(
                "{name}: scalar {scalar:.3} ns/op, NEON {neon:.3} ns/op, {:.3}x",
                scalar / neon
            );
        }

        fn bench_bag<const D: usize>(rng: &mut SmallRng) {
            fn run(acc: &mut [i32], weights: &[i8], add: impl Fn(&mut [i32], &[i8])) {
                // Model descriptors supply widths at runtime.
                let acc = black_box(acc);
                for row in black_box(weights).chunks_exact(acc.len()) {
                    add(acc, row);
                }
            }
            const ROWS: usize = 64;
            let weights: [[i8; D]; ROWS] =
                std::array::from_fn(|_| std::array::from_fn(|_| rng.next_u32() as i8));
            let weights = weights.as_flattened();
            let mut scalar_acc = [0; D];
            let mut neon_acc = [0; D];
            compare(
                &format!("D={D} (one bag row)"),
                ROWS,
                || run(&mut scalar_acc, weights, bag_sum_scalar),
                || run(&mut neon_acc, weights, bag_accumulate_i32),
            );
            assert_eq!(scalar_acc, neon_acc);
        }

        fn bench_linear<const IN: usize, const OUT: usize>(rng: &mut SmallRng) {
            fn run(
                out: &mut [i32],
                weights: &[i8],
                input: &[i8],
                dot: impl Fn(&[i8], &[i8]) -> i32,
            ) {
                let input = black_box(input);
                for (out, row) in black_box(out)
                    .iter_mut()
                    .zip(black_box(weights).chunks_exact(input.len()))
                {
                    *out = dot(row, input);
                }
            }
            let weights: [[i8; IN]; OUT] =
                std::array::from_fn(|_| std::array::from_fn(|_| rng.next_u32() as i8));
            let weights = weights.as_flattened();
            let input: [i8; IN] = std::array::from_fn(|_| rng.next_u32() as i8);
            let mut scalar_out = [0; OUT];
            let mut neon_out = [0; OUT];
            compare(
                &format!("Linear({IN},{OUT}) (integer dots)"),
                1,
                || run(&mut scalar_out, weights, &input, dot_i8_scalar),
                || run(&mut neon_out, weights, &input, dot_i8),
            );
            assert_eq!(scalar_out, neon_out);
        }

        let mut rng = SmallRng::seed_from_u64(0x1_48_42_4e);
        bench_bag::<64>(&mut rng);
        bench_bag::<144>(&mut rng);
        bench_bag::<256>(&mut rng);
        bench_linear::<144, 128>(&mut rng);
        bench_linear::<128, 96>(&mut rng);
        bench_linear::<96, 149>(&mut rng);
        bench_linear::<256, 192>(&mut rng);
        bench_linear::<192, 128>(&mut rng);
        bench_linear::<256, 256>(&mut rng);
        bench_linear::<256, 160>(&mut rng);
        bench_linear::<160, 149>(&mut rng);
    }

    #[test]
    fn dot_i8_matches_scalar_bit_exact() {
        let mut rng = SmallRng::seed_from_u64(0x5D07_BEEF_CAFE_BABEu64);
        // Test every length 0..=512 (covering 64-byte unrolled chunks, 16-byte mid-chunks, and 0..15 scalar tails)
        for len in 0..=512usize {
            let a: Vec<i8> = (0..len).map(|_| rng.next_u32() as i8).collect();
            let b: Vec<i8> = (0..len).map(|_| rng.next_u32() as i8).collect();
            assert_eq!(
                dot_i8(&a, &b),
                dot_i8_scalar(&a, &b),
                "random mismatch at len={len}"
            );
            let b_nn: Vec<i8> = b.iter().map(|&v| (v as u8 & 0x7F) as i8).collect();
            assert_eq!(
                dot_i8_nonneg_rhs(&a, &b_nn),
                dot_i8_scalar(&a, &b_nn),
                "nonneg_rhs random mismatch at len={len}"
            );
        }
        // Extremal i8::MIN * i8::MIN (+16384), i8::MIN * i8::MAX (-16256), i8::MAX * i8::MAX (+16129)
        for len in [0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256, 512] {
            for (va, vb) in [
                (i8::MIN, i8::MIN),
                (i8::MIN, i8::MAX),
                (i8::MAX, i8::MIN),
                (i8::MAX, i8::MAX),
                (-1, -1),
                (127, -128),
            ] {
                let a = vec![va; len];
                let b = vec![vb; len];
                assert_eq!(
                    dot_i8(&a, &b),
                    dot_i8_scalar(&a, &b),
                    "extremal ({va},{vb}) mismatch at len={len}"
                );
                if vb >= 0 {
                    assert_eq!(
                        dot_i8_nonneg_rhs(&a, &b),
                        dot_i8_scalar(&a, &b),
                        "nonneg_rhs extremal ({va},{vb}) mismatch at len={len}"
                    );
                }
            }
        }
    }

    fn build_tiny() -> Vec<u8> {
        // Hand-build a minimal valid belief-kind container with 1 descriptor
        // (embedding bag 4 rows x 2 cols) using our own layout rules.
        let mut desc = Vec::new();
        // payloads: q 8 bytes, scale 2*4, bias 2*4, each 16-aligned.
        // header 32 + desc 32 = 64, already aligned.
        let q_off = 64usize;
        let s_off = 80usize; // 64+8=72 -> align 80
        let b_off = 96usize; // 80+8=88 -> align 96
        let total = 104usize;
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
    fn quantization_uses_float32_at_half_bin_boundary() {
        let (q, _) = quantize_channel(&[0.8079408, 0.2067565]);
        assert_eq!(q, vec![127, 32]);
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
        assert!(
            m.validate_belief().is_err(),
            "tiny kernel fixture is not a deployable belief network"
        );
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
        assert!(IhbnModel::load_for(&file, ModelRules::PlayOk75Pairwise).is_err());
        assert!(IhbnModel::load_for(&file, ModelRules::CardGamesIo100).is_ok());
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

    #[test]
    fn dot4_matches_scalar_across_lengths_and_extremes() {
        for len in [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 256, 384, 512] {
            let b_nonneg: Vec<i8> = (0..len).map(|i| ((i * 37 + 11) % 128) as i8).collect();
            let b_signed: Vec<i8> = (0..len).map(|i| (((i * 53 + 7) % 256) as i32 - 128) as i8).collect();
            let w0: Vec<i8> = (0..len).map(|i| (((i * 19 + 3) % 256) as i32 - 128) as i8).collect();
            let w1: Vec<i8> = (0..len).map(|i| (((i * 29 + 17) % 256) as i32 - 128) as i8).collect();
            let w2: Vec<i8> = (0..len).map(|i| (((i * 41 + 23) % 256) as i32 - 128) as i8).collect();
            let w3: Vec<i8> = (0..len).map(|i| (((i * 61 + 31) % 256) as i32 - 128) as i8).collect();
            let expected_nn = [
                dot_i8_scalar(&w0, &b_nonneg),
                dot_i8_scalar(&w1, &b_nonneg),
                dot_i8_scalar(&w2, &b_nonneg),
                dot_i8_scalar(&w3, &b_nonneg),
            ];
            assert_eq!(dot4_i8_nonneg_rhs(&w0, &w1, &w2, &w3, &b_nonneg), expected_nn, "len={len}");
            let expected_s = [
                dot_i8_scalar(&w0, &b_signed),
                dot_i8_scalar(&w1, &b_signed),
                dot_i8_scalar(&w2, &b_signed),
                dot_i8_scalar(&w3, &b_signed),
            ];
            assert_eq!(dot4_i8(&w0, &w1, &w2, &w3, &b_signed), expected_s, "len={len}");
        }
        // Extremal (-128 * 127) saturation check across 512 lanes.
        let w_min = vec![-128i8; 512];
        let w_max = vec![127i8; 512];
        let b_max = vec![127i8; 512];
        assert_eq!(
            dot4_i8_nonneg_rhs(&w_min, &w_max, &w_min, &w_max, &b_max),
            [
                -128 * 127 * 512,
                127 * 127 * 512,
                -128 * 127 * 512,
                127 * 127 * 512,
            ]
        );
    }

    #[test]
    fn signed_rhs127_kernels_bit_exact_with_scalar() {
        let mut rng = SmallRng::seed_from_u64(0xCAFE_F00D_1234_5678u64);
        // Test all lengths 0..=140 plus large transformer dims (192, 256, 384, 512, 768)
        let mut lens: Vec<usize> = (0..=140).collect();
        lens.extend_from_slice(&[192, 256, 320, 384, 512, 768]);
        for len in lens {
            let gen_w = |rng: &mut SmallRng| -> Vec<i8> {
                (0..len).map(|_| rng.next_u32() as i8).collect()
            };
            let gen_x127 = |rng: &mut SmallRng| -> Vec<i8> {
                (0..len)
                    .map(|_| {
                        let v = rng.next_u32() as i8;
                        if v == i8::MIN { -127 } else { v }
                    })
                    .collect()
            };
            let w0 = gen_w(&mut rng);
            let w1 = gen_w(&mut rng);
            let w2 = gen_w(&mut rng);
            let w3 = gen_w(&mut rng);
            let x0 = gen_x127(&mut rng);
            let x1 = gen_x127(&mut rng);
            let x2 = gen_x127(&mut rng);
            let x3 = gen_x127(&mut rng);

            assert_eq!(
                dot_i8_signed_rhs127(&w0, &x0),
                dot_i8_scalar(&w0, &x0),
                "dot_signed len={len}"
            );
            assert_eq!(
                dot4_i8_signed_rhs127(&w0, &w1, &w2, &w3, &x0),
                [
                    dot_i8_scalar(&w0, &x0),
                    dot_i8_scalar(&w1, &x0),
                    dot_i8_scalar(&w2, &x0),
                    dot_i8_scalar(&w3, &x0),
                ],
                "dot4_signed len={len}"
            );
            let got4x2 = dot4x2_i8_signed_rhs127(&w0, &w1, &w2, &w3, &x0, &x1);
            let ws = [&w0, &w1, &w2, &w3];
            let xs = [&x0, &x1, &x2, &x3];
            for r in 0..4 {
                for t in 0..2 {
                    assert_eq!(
                        got4x2[r][t],
                        dot_i8_scalar(ws[r], xs[t]),
                        "dot4x2 len={len} r={r} t={t}"
                    );
                }
            }
            let got4x4 = dot4x4_i8_signed_rhs127(&w0, &w1, &w2, &w3, &x0, &x1, &x2, &x3);
            for r in 0..4 {
                for t in 0..4 {
                    assert_eq!(
                        got4x4[r][t],
                        dot_i8_scalar(ws[r], xs[t]),
                        "dot4x4 len={len} r={r} t={t}"
                    );
                }
            }
            let w4 = gen_w(&mut rng);
            let w5 = gen_w(&mut rng);
            let w6 = gen_w(&mut rng);
            let w7 = gen_w(&mut rng);
            let x4 = gen_x127(&mut rng);
            let x5 = gen_x127(&mut rng);
            let x6 = gen_x127(&mut rng);
            let x7 = gen_x127(&mut rng);
            let ws8 = [
                w0.as_slice(),
                w1.as_slice(),
                w2.as_slice(),
                w3.as_slice(),
                w4.as_slice(),
                w5.as_slice(),
                w6.as_slice(),
                w7.as_slice(),
            ];
            let xs8 = [
                x0.as_slice(),
                x1.as_slice(),
                x2.as_slice(),
                x3.as_slice(),
                x4.as_slice(),
                x5.as_slice(),
                x6.as_slice(),
                x7.as_slice(),
            ];
            let got8x8 = dot8x8_i8_signed_rhs127(ws8, xs8);
            for r in 0..8 {
                for t in 0..8 {
                    assert_eq!(
                        got8x8[r][t],
                        dot_i8_scalar(ws8[r], xs8[t]),
                        "dot8x8 len={len} r={r} t={t}"
                    );
                }
            }
        }
        // Extremal saturation boundary check: w = -128 or +127, x = -127 or +127
        for len in [7usize, 8, 15, 16, 31, 32, 33, 63, 64, 65, 96, 256, 768] {
            let w_min = vec![-128i8; len];
            let w_max = vec![127i8; len];
            let x_min = vec![-127i8; len];
            let x_max = vec![127i8; len];
            let got = dot4x2_i8_signed_rhs127(&w_min, &w_max, &w_min, &w_max, &x_min, &x_max);
            assert_eq!(got[0], [128 * 127 * len as i32, -128 * 127 * len as i32]);
            assert_eq!(got[1], [-127 * 127 * len as i32, 127 * 127 * len as i32]);
            let got4 = dot4x4_i8_signed_rhs127(
                &w_min, &w_max, &w_min, &w_max, &x_min, &x_max, &x_min, &x_max,
            );
            assert_eq!(
                got4[0],
                [
                    128 * 127 * len as i32,
                    -128 * 127 * len as i32,
                    128 * 127 * len as i32,
                    -128 * 127 * len as i32
                ]
            );
            assert_eq!(
                got4[1],
                [
                    -127 * 127 * len as i32,
                    127 * 127 * len as i32,
                    -127 * 127 * len as i32,
                    127 * 127 * len as i32
                ]
            );
            let got8 = dot8x8_i8_signed_rhs127(
                [
                    &w_min, &w_max, &w_min, &w_max, &w_min, &w_max, &w_min, &w_max,
                ],
                [
                    &x_min, &x_max, &x_min, &x_max, &x_min, &x_max, &x_min, &x_max,
                ],
            );
            assert_eq!(got8[0][0], 128 * 127 * len as i32);
            assert_eq!(got8[0][1], -128 * 127 * len as i32);
            assert_eq!(got8[7][6], -127 * 127 * len as i32);
            assert_eq!(got8[7][7], 127 * 127 * len as i32);
            assert_eq!(dot_i8_signed_rhs127(&w_min, &x_min), 128 * 127 * len as i32);
            assert_eq!(dot_i8_signed_rhs127(&w_min, &x_max), -128 * 127 * len as i32);
        }
    }

    #[test]
    fn v4_rmsnorm_and_meta_container_validation() {
        // Build a minimal 17-desc transformer container to exercise OP_META_U32 and OP_RMSNORM.
        let mut descs = vec![IhbnWriteDesc::MetaU32 {
            values: vec![1, 16, 2, 32, 0, 0, 52, 0, 16, 0, 0, 0, 0, 0, 0, 0],
        }];
        for _ in 0..15 {
            descs.push(IhbnWriteDesc::Affine {
                rows: 4,
                cols: 4,
                q: vec![1i8; 16],
                scales: vec![0.1f32; 4],
                biases: vec![0.0f32; 4],
            });
        }
        descs.push(IhbnWriteDesc::RmsNorm {
            dim: 4,
            eps: 1e-6,
            weights: vec![1.0, -2.0, 0.5, 3.0],
        });
        let bytes = write_ihbn_bytes(
            MODEL_KIND_PLAY_TRANSFORMER,
            ModelRules::CardGamesIo100.as_u32(),
            ARCH_ID_PLAY_V4_TRANSFORMER,
            &descs,
        )
        .unwrap();
        let m = IhbnModel::load(&bytes).unwrap();
        assert_eq!(m.model_kind, MODEL_KIND_PLAY_TRANSFORMER);
        assert_eq!(m.arch_id, ARCH_ID_PLAY_V4_TRANSFORMER);
        let meta = m.meta_u32(0).unwrap();
        assert_eq!(meta[0], 1);
        assert_eq!(meta[1], 16);
        let mut out = [0.0f32; 4];
        m.rmsnorm_into(16, &[3.0, -4.0, 0.0, 0.0], &mut out).unwrap();
        // mean(x^2) = 25/4 = 6.25 -> rms = 2.5 -> x/rms = [1.2, -1.6, 0, 0] -> * w = [1.2, 3.2, 0, 0]
        assert!((out[0] - 1.2).abs() < 1e-5, "{out:?}");
        assert!((out[1] - 3.2).abs() < 1e-5, "{out:?}");
        assert!((out[2] - 0.0).abs() < 1e-5, "{out:?}");
    }
}
