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
pub const ARCH_ID_PLAY_V1: u32 = 0x0001_0002;
pub const ARCH_ID_PLAY_V2: u32 = 0x0001_0003;
pub const ARCH_ID_PLAY_V3: u32 = 0x0001_0004;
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
        let desc_count = ru32(bytes, 20) as usize;
        let arch_ok = match model_kind {
            MODEL_KIND_PLAY => {
                (arch_id == ARCH_ID_PLAY_V1 && desc_count == 5)
                    || ((arch_id == ARCH_ID_PLAY_V2 || arch_id == ARCH_ID_PLAY_V3)
                        && desc_count == 6)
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
    fn q_row(&self, d: &Descriptor, row: usize) -> &[i8] {
        let start = d.q_offset + row * d.cols;
        let bytes = &self.data[start..start + d.cols];
        // SAFETY: i8 and u8 have the same layout and all bit patterns are valid.
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len()) }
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
}
