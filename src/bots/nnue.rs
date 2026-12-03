//! Wave 2B · Play policy + factored 144-component / 4-moon value NNUE and the
//! 286-pass neural ranker (V5 spec §2, §3, §1.1, §1.4, §6).
//!
//! MERGE ISOLATION: this file is deliberately self-contained. The shared
//! canonical observation encoder ( §1.1), the `.ihbn` ABI ( §1.4) and the
//! utility normalisation are implemented here verbatim so this branch compiles
//! and passes standalone, without depending on `src/ml/*` (owned by the
//! parallel Wave 2A agent). Field order, table order, architecture sizes and
//! component indexing follow the spec exactly; see the doc comments below.
//!
//! Seat convention ( §0): network seat `r = (absolute - my_seat) & 3`, relative
//! seat 0 is always the observer. The utility cache is stored in *absolute*
//! seat order and rotated at query time.

use std::sync::Mutex;

use crate::core::card::{Card, CardSet, PassDirection};
use crate::core::rules::MatchObjective;
use crate::core::utility::hand_outcome_utility_with_rules;
use crate::core::{Bot, PlayerView};

// ===========================================================================
// §0 / §1.4 · constants
// ===========================================================================

pub const OBS_SCHEMA: u32 = 0x0005_0001;
pub const IHBN_FORMAT_VERSION: u16 = 1;
pub const MODEL_KIND_BELIEF: u8 = 1;
pub const MODEL_KIND_PLAY: u8 = 2;
pub const MODEL_KIND_PASS: u8 = 3;
pub const IHBN_QUANT_INT8: u8 = 1;

/// Rules id 0: WinnerTakeAll, classic moon scoring.
/// Rules id 1: PlayOK (PlayOkPairwise objective + `-26` moon option, target 75).
pub const RULES_WINNER_TAKE_ALL: u32 = 0;
pub const RULES_PLAYOK75: u32 = 1;

#[inline(always)]
pub fn rules_objective(rules_id: u32) -> (MatchObjective, bool) {
    if rules_id == RULES_PLAYOK75 {
        (MatchObjective::PlayOkPairwise, true)
    } else {
        (MatchObjective::WinnerTakeAll, false)
    }
}

pub const PLAY_BAG_D: usize = 144;
pub const PASS_BAG_D: usize = 64;
pub const NUM_COMPONENTS: usize = 144; // 4 w * 4 q * 9 k
pub const NUM_VALUE_LOGITS: usize = 149; // 5 + 144
pub const NUM_TRIPLES: usize = 286;
pub const NUM_PAIRS: usize = 78; // C(13,2)
pub const PAIR_MATRIX_ROWS: usize = 3 * 1326; // 3 dirs * C(52,2)

/// Component index: `((w*4 + q)*9 + k)`.
#[inline(always)]
pub const fn component_index(w: usize, q: usize, k: usize) -> usize {
    (w * 4 + q) * 9 + k
}

/// Pair id for global card ids `i<j`: `j*(j-1)/2 + i`.
#[inline(always)]
pub const fn pair_id(i: usize, j: usize) -> usize {
    debug_assert!(i < j);
    j * (j - 1) / 2 + i
}

/// Pair matrix row: `dir*1326 + pair_id`.
#[inline(always)]
pub const fn pair_row(dir: usize, i: usize, j: usize) -> usize {
    dir * 1326 + pair_id(i, j)
}

// ===========================================================================
// §1.1 · canonical observation
// ===========================================================================

/// Card fields `uint8[52,7]` and global fields `uint8[54]` per §1.1.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CanonicalObs {
    pub cards: [[u8; 7]; 52],
    pub globals: [u8; 54],
}

impl Default for CanonicalObs {
    fn default() -> Self {
        Self { cards: [[0u8; 7]; 52], globals: [0u8; 54] }
    }
}

impl CanonicalObs {
    pub fn legal_mask(&self) -> u64 {
        let mut m = 0u64;
        for c in 0..52 {
            if self.cards[c][5] != 0 {
                m |= 1u64 << c;
            }
        }
        m
    }
    pub fn played_count(&self) -> usize {
        self.cards.iter().filter(|c| c[3] != 0).count()
    }
    pub fn hand_cards(&self) -> Vec<u8> {
        (0..52u8).filter(|&c| self.cards[c as usize][0] != 0).collect()
    }
    pub fn phase(&self) -> u8 {
        self.globals[42]
    }
    pub fn pass_dir(&self) -> u8 {
        self.globals[43]
    }
}

/// `max_encoded_value+1` per global field ( §1.1). Global 50 (rules id) is the
/// single category-zero row: one rules id per checkpoint.
pub fn global_table_rows(g: usize) -> usize {
    match g {
        0..=9 => 256,
        10..=25 => 2,
        26..=29 => 2,
        30..=33 => 14,
        34..=37 => 27,
        38..=41 => 14,
        42 => 2,
        43 => 4,
        44 => 5,
        45 => 13,
        46 => 4,
        47..=49 => 2,
        50 => 1,
        51 => 5,
        52 => 5,
        53 => 17,
        _ => 1,
    }
}

/// Start row of each global table inside the concatenated bag descriptor.
pub fn global_table_offsets() -> [usize; 54] {
    let mut off = [0usize; 54];
    let mut acc = 0usize;
    for g in 0..54 {
        off[g] = acc;
        acc += global_table_rows(g);
    }
    off
}

pub const PLAY_BAG_ROWS: usize = 4 * 52 + 52 * 7 + 52 * 52 * 4 + 2882; // 14270
pub const PASS_BAG_ROWS: usize = 52 + 2882; // 2934

/// Bag row layout (§1.1): binary planes 0,1,2,5, then domain, then joint
/// history, then globals in offset order. Returns rows in table order.
pub fn play_bag_rows(obs: &CanonicalObs) -> Vec<usize> {
    let goff = global_table_offsets();
    let mut rows = Vec::with_capacity(220);
    for &plane in &[0usize, 1, 2, 5] {
        for c in 0..52 {
            if obs.cards[c][plane] != 0 {
                rows.push(plane * 52 + c);
            }
        }
    }
    // domain base = 208; row = base + card*7 + (mask-1)
    for c in 0..52 {
        let m = obs.cards[c][6];
        if m != 0 {
            rows.push(208 + c * 7 + (m as usize - 1));
        }
    }
    // joint base = 208 + 364 = 572; row = base + ((card*52 + ord-1)*4 + actor)
    for c in 0..52 {
        let ord = obs.cards[c][3];
        if ord != 0 {
            let actor = obs.cards[c][4] as usize; // 1+r stored
            rows.push(572 + ((c * 52 + (ord as usize - 1)) * 4 + (actor - 1)));
        }
    }
    let gbase = 572 + 52 * 52 * 4;
    for g in 0..54 {
        rows.push(gbase + goff[g] + obs.globals[g] as usize);
    }
    rows
}

/// Pass bag (§3): only the 52 hand rows and the 54 global tables.
pub fn pass_bag_rows(obs: &CanonicalObs) -> Vec<usize> {
    let goff = global_table_offsets();
    let mut rows = Vec::with_capacity(70);
    for c in 0..52 {
        if obs.cards[c][0] != 0 {
            rows.push(c);
        }
    }
    for g in 0..54 {
        rows.push(52 + goff[g] + obs.globals[g] as usize);
    }
    rows
}

fn suit_counts(hand: CardSet) -> [u8; 4] {
    let mut out = [0u8; 4];
    for c in hand.iter() {
        out[c.suit_idx()] += 1;
    }
    out
}

/// Encode a `PlayerView` for `view.seat`. `phase`: 0 = pass, 1 = play.
/// `initial_hand` is excluded (§0). Relative seats throughout.
pub fn encode_view(view: &PlayerView, phase: u8) -> CanonicalObs {
    let seat = view.seat;
    let rel = |abs: usize| ((abs + 4 - seat) & 3) as u8;
    let mut obs = CanonicalObs::default();

    // --- played ordinals & actors (completed tricks, then current trick) ---
    let mut ordinal = [0u8; 52];
    let mut actor = [0u8; 52];
    let mut ord = 1u8;
    for t in 0..(view.history_len as usize) {
        let tr = &view.history[t];
        for pos in 0..4 {
            let c = tr.cards[pos].0 as usize;
            ordinal[c] = ord;
            actor[c] = rel(((tr.leader as usize) + pos) & 3) + 1;
            ord += 1;
        }
    }
    for pos in 0..(view.trick_len as usize) {
        let c = view.trick_cards[pos].0 as usize;
        ordinal[c] = ord;
        actor[c] = rel((view.trick_leader + pos) & 3) + 1;
        ord += 1;
    }

    // --- legal mask (only when it is actually our turn in play phase) ---
    let current_abs = (view.trick_leader + view.trick_len as usize) & 3;
    let my_turn = phase == 1 && current_abs == seat && view.trick_len < 4;
    let legal = if my_turn { view.legal_moves() } else { CardSet::EMPTY };

    // recipient of my outbound pass, relative (for domain singletons)
    let outbound_recipient_rel: Option<usize> = match view.pass_dir {
        PassDirection::Left => Some(1),
        PassDirection::Right => Some(3),
        PassDirection::Across => Some(2),
        PassDirection::Hold => None,
    };

    for c in 0..52usize {
        let card = Card(c as u8);
        let mut f = [0u8; 7];
        f[0] = u8::from(view.hand.contains(card));
        f[1] = u8::from(view.passed_out.contains(card));
        f[2] = u8::from(view.received.contains(card));
        f[3] = ordinal[c];
        f[4] = actor[c];
        f[5] = u8::from(phase == 1 && legal.contains(card));
        if phase == 1 && f[0] == 0 && f[3] == 0 {
            // unseen: domain mask
            if view.passed_out.contains(card) {
                if let Some(r) = outbound_recipient_rel {
                    if r >= 1 {
                        f[6] = 1u8 << (r - 1);
                    }
                }
            } else {
                f[6] = 0b111;
            }
        }
        obs.cards[c] = f;
    }

    // --- globals ---
    let mut g = [0u8; 54];
    for r in 0..4 {
        let u = (view.match_scores[(seat + r) & 3] as i32 + 32768) as u16;
        g[r * 2] = (u & 0xFF) as u8;
        g[r * 2 + 1] = (u >> 8) as u8;
    }
    g[8] = (view.target_score & 0xFF) as u8;
    g[9] = (view.target_score >> 8) as u8;
    let mut o = 10usize;
    for r in 0..4 {
        for s in 0..4 {
            g[o] = u8::from(view.is_void((seat + r) & 3, crate::core::Suit::from_u8(s as u8)));
            o += 1;
        }
    }
    for r in 0..4 {
        g[26 + r] = u8::from(view.only_penalty_trick0[(seat + r) & 3]);
    }
    for r in 0..4 {
        g[30 + r] = view.hand_sizes[(seat + r) & 3];
    }
    for r in 0..4 {
        g[34 + r] = view.hand_points[(seat + r) & 3];
    }
    let sc = suit_counts(view.hand);
    g[38..42].copy_from_slice(&sc);
    g[42] = phase;
    g[43] = view.pass_dir as u8;
    let pre_pass = phase == 0;
    if pre_pass {
        g[44] = 4;
        g[45] = 0;
        g[46] = 0;
    } else {
        g[44] = rel(view.trick_leader);
        g[45] = view.trick_idx;
        g[46] = view.trick_len;
    }
    g[47] = u8::from(view.hearts_broken);
    let hold = view.pass_dir == PassDirection::Hold;
    g[48] = u8::from(phase == 1 && (hold || !view.passed_out.is_empty()));
    g[49] = u8::from(phase == 1 && (hold || view.received_from.is_some() || !view.received.is_empty()));
    g[50] = 0; // rules id: category zero in-checkpoint (§1.1)
    // first-trick leader
    if view.history_len > 0 {
        g[51] = rel(view.history[0].leader as usize);
    } else if phase == 1 && view.trick_idx == 0 && view.trick_len > 0 {
        g[51] = rel(view.trick_leader);
    } else if phase == 1 && view.trick_idx > 0 {
        g[51] = rel(view.trick_leader); // unreachable in practice; keep available
    } else {
        g[51] = 4;
    }
    if view.trick_len > 0 {
        if let Some((w, _, pts)) = view.current_trick_status() {
            g[52] = rel(w);
            g[53] = pts;
        }
    }
    obs.globals = g;
    obs
}

pub fn encode_view_play(view: &PlayerView) -> CanonicalObs {
    encode_view(view, 1)
}
pub fn encode_view_pass(view: &PlayerView) -> CanonicalObs {
    encode_view(view, 0)
}

/// Pre-pass observation from the `Bot::choose_pass` signature (absolute scores).
pub fn encode_prepass(
    hand: CardSet,
    seat: usize,
    pass_dir: PassDirection,
    match_scores: [i16; 4],
    target_score: u16,
) -> CanonicalObs {
    let mut obs = CanonicalObs::default();
    for c in hand.iter() {
        obs.cards[c.0 as usize][0] = 1;
    }
    let mut g = [0u8; 54];
    for r in 0..4 {
        let u = (match_scores[(seat + r) & 3] as i32 + 32768) as u16;
        g[r * 2] = (u & 0xFF) as u8;
        g[r * 2 + 1] = (u >> 8) as u8;
    }
    g[8] = (target_score & 0xFF) as u8;
    g[9] = (target_score >> 8) as u8;
    for r in 0..4 {
        g[30 + r] = 13;
    }
    g[38..42].copy_from_slice(&suit_counts(hand));
    g[42] = 0;
    g[43] = pass_dir as u8;
    g[44] = 4;
    g[51] = 4;
    g[52] = 4;
    obs.globals = g;
    obs
}

// ===========================================================================
// §1.4 · .ihbn loader + integer inference
// ===========================================================================

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

#[derive(Copy, Clone, Debug)]
pub struct IhbnDescriptor {
    pub id: u16,
    pub op: u8,
    pub rows: u32,
    pub cols: u32,
    pub q_offset: u32,
    pub scale_offset: u32,
    pub bias_offset: u32,
    pub q_len: u32,
}

pub struct IhbnFile<'a> {
    pub data: &'a [u8],
    pub model_kind: u8,
    pub rules_id: u32,
    pub arch_id: u32,
    pub descriptors: Vec<IhbnDescriptor>,
}

fn rd_u16(d: &[u8], o: usize) -> u32 {
    u16::from_le_bytes([d[o], d[o + 1]]) as u32
}
fn rd_u32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

impl<'a> IhbnFile<'a> {
    pub fn load(data: &'a [u8], expected_kind: u8) -> Result<Self, String> {
        if data.len() < 32 {
            return Err("ihbn: truncated header".into());
        }
        if &data[0..4] != b"IHBN" {
            return Err("ihbn: bad magic".into());
        }
        if rd_u16(data, 4) as u16 != IHBN_FORMAT_VERSION {
            return Err("ihbn: unsupported format version".into());
        }
        let kind = data[6];
        if kind != expected_kind {
            return Err(format!("ihbn: model_kind {kind} != expected {expected_kind}"));
        }
        if data[7] != IHBN_QUANT_INT8 {
            return Err("ihbn: unsupported quantization".into());
        }
        if rd_u32(data, 8) != OBS_SCHEMA {
            return Err("ihbn: unsupported observation schema".into());
        }
        let rules_id = rd_u32(data, 12);
        let arch_id = rd_u32(data, 16);
        if arch_id != 0x0001_0000 + kind as u32 {
            return Err("ihbn: architecture id mismatch".into());
        }
        let ndesc = rd_u32(data, 20) as usize;
        let file_len = rd_u32(data, 24) as usize;
        if file_len != data.len() {
            return Err("ihbn: file length mismatch".into());
        }
        if rd_u32(data, 28) != crc32_ieee(&data[32..]) {
            return Err("ihbn: CRC mismatch".into());
        }
        let desc_end = 32 + ndesc * 32;
        if desc_end > data.len() {
            return Err("ihbn: truncated descriptors".into());
        }
        let mut descs = Vec::with_capacity(ndesc);
        let mut payload_ranges: Vec<(usize, usize)> = Vec::new();
        for i in 0..ndesc {
            let o = 32 + i * 32;
            let d = IhbnDescriptor {
                id: rd_u16(data, o) as u16,
                op: data[o + 2],
                rows: rd_u32(data, o + 4),
                cols: rd_u32(data, o + 8),
                q_offset: rd_u32(data, o + 12),
                scale_offset: rd_u32(data, o + 16),
                bias_offset: rd_u32(data, o + 20),
                q_len: rd_u32(data, o + 24),
            };
            if d.id as usize != i {
                return Err("ihbn: descriptor ids must increase from zero".into());
            }
            if d.reserved_ok(data, o) == false {
                return Err("ihbn: reserved descriptor fields must be zero".into());
            }
            if d.q_len as usize != (d.rows as usize) * (d.cols as usize) {
                return Err("ihbn: q_len != rows*cols".into());
            }
            for (off, len) in [
                (d.q_offset as usize, d.q_len as usize),
                (d.scale_offset as usize, 0usize), // filled below per op
                (d.bias_offset as usize, 0usize),
            ] {
                let _ = (off, len);
            }
            // scale/bias lengths: bag -> per column (cols); affine -> per row (rows)
            let n_scale = match d.op {
                1 => d.cols as usize,
                2 => d.rows as usize,
                _ => return Err(format!("ihbn: unknown op {}", d.op)),
            };
            let ranges = [
                (d.q_offset as usize, d.q_len as usize),
                (d.scale_offset as usize, n_scale * 4),
                (d.bias_offset as usize, n_scale * 4),
            ];
            for (off, len) in ranges {
                if off < desc_end || off + len > data.len() {
                    return Err("ihbn: payload out of bounds".into());
                }
                if off % 16 != 0 {
                    return Err("ihbn: payload start not 16-byte aligned".into());
                }
                for &(a, b) in &payload_ranges {
                    if off < b && a < off + len {
                        return Err("ihbn: overlapping payloads".into());
                    }
                }
                payload_ranges.push((off, off + len));
                // validate scales/biases
                if off == d.scale_offset as usize {
                    for k in 0..n_scale {
                        let s = f32::from_le_bytes([
                            data[off + 4 * k],
                            data[off + 4 * k + 1],
                            data[off + 4 * k + 2],
                            data[off + 4 * k + 3],
                        ]);
                        if !s.is_finite() || s <= 0.0 {
                            return Err("ihbn: non-positive/non-finite scale".into());
                        }
                    }
                }
                if off == d.bias_offset as usize {
                    for k in 0..n_scale {
                        let s = f32::from_le_bytes([
                            data[off + 4 * k],
                            data[off + 4 * k + 1],
                            data[off + 4 * k + 2],
                            data[off + 4 * k + 3],
                        ]);
                        if !s.is_finite() {
                            return Err("ihbn: non-finite bias".into());
                        }
                    }
                }
            }
            descs.push(d);
        }
        Ok(Self { data, model_kind: kind, rules_id, arch_id, descriptors: descs })
    }
}

impl IhbnDescriptor {
    fn reserved_ok(&self, data: &[u8], o: usize) -> bool {
        data[o + 3] == 0 && rd_u32(data, o + 28) == 0
    }
}

/// One INT8 layer (embedding bag `op=1` or affine `op=2`).
#[derive(Clone, Debug)]
pub struct Layer {
    pub rows: usize,
    pub cols: usize,
    pub is_bag: bool,
    pub q: Vec<i8>,
    pub scale: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Layer {
    fn from_descriptor(f: &IhbnFile, d: &IhbnDescriptor) -> Result<Self, String> {
        let (rows, cols) = (d.rows as usize, d.cols as usize);
        let qo = d.q_offset as usize;
        let mut q = vec![0i8; rows * cols];
        for i in 0..rows * cols {
            q[i] = f.data[qo + i] as i8;
        }
        let n = if d.op == 1 { cols } else { rows };
        let read_f32s = |off: usize| -> Vec<f32> {
            (0..n)
                .map(|k| {
                    f32::from_le_bytes([
                        f.data[off + 4 * k],
                        f.data[off + 4 * k + 1],
                        f.data[off + 4 * k + 2],
                        f.data[off + 4 * k + 3],
                    ])
                })
                .collect()
        };
        Ok(Self {
            rows,
            cols,
            is_bag: d.op == 1,
            q,
            scale: read_f32s(d.scale_offset as usize),
            bias: read_f32s(d.bias_offset as usize),
        })
    }

    fn expect_dims(&self, rows: usize, cols: usize, name: &str) -> Result<(), String> {
        if self.rows != rows || self.cols != cols {
            return Err(format!(
                "ihbn: {name} dims {}x{} != expected {rows}x{cols}",
                self.rows, self.cols
            ));
        }
        Ok(())
    }

    /// Affine forward: `bias + dot_i32(qw, qx)*s/127`, optional CReLU.
    /// `qx = round_ties_even(127*x)` (§1.4).
    pub fn affine(&self, x: &[f32], crelu: bool) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.cols);
        let qx: Vec<i32> = x
            .iter()
            .map(|&v| (127.0 * v).round_ties_even().clamp(-127.0, 127.0) as i32)
            .collect();
        let mut out = vec![0f32; self.rows];
        for r in 0..self.rows {
            let row = &self.q[r * self.cols..(r + 1) * self.cols];
            let mut dot: i32 = 0;
            for (j, &w) in row.iter().enumerate() {
                dot += (w as i32) * qx[j];
            }
            let mut v = self.bias[r] + (dot as f32) * self.scale[r] / 127.0;
            if crelu {
                v = v.clamp(0.0, 1.0);
            }
            out[r] = v;
        }
        out
    }

    /// Single affine output row (used for the gathered pass pair head).
    pub fn affine_row(&self, r: usize, qx: &[i32]) -> f32 {
        let row = &self.q[r * self.cols..(r + 1) * self.cols];
        let mut dot: i32 = 0;
        for (j, &w) in row.iter().enumerate() {
            dot += (w as i32) * qx[j];
        }
        self.bias[r] + (dot as f32) * self.scale[r] / 127.0
    }

    /// Embedding bag: i32 sum of selected rows, then `bias + s_col*sum`, CReLU.
    pub fn bag(&self, rows_idx: &[usize]) -> Vec<f32> {
        let mut acc = vec![0i32; self.cols];
        for &r in rows_idx {
            let row = &self.q[r * self.cols..(r + 1) * self.cols];
            for j in 0..self.cols {
                acc[j] += row[j] as i32;
            }
        }
        (0..self.cols)
            .map(|j| (self.bias[j] + self.scale[j] * acc[j] as f32).clamp(0.0, 1.0))
            .collect()
    }
}

#[inline(always)]
pub fn quantize_row(x: &[f32]) -> Vec<i32> {
    x.iter().map(|&v| (127.0 * v).round_ties_even().clamp(-127.0, 127.0) as i32).collect()
}

fn softmax_masked(logits: &[f32], allowed: &[bool]) -> Vec<f32> {
    let mut m = f32::NEG_INFINITY;
    for (i, &l) in logits.iter().enumerate() {
        if allowed[i] {
            m = m.max(l);
        }
    }
    let mut out = vec![0f32; logits.len()];
    if !m.is_finite() {
        return out;
    }
    let mut s = 0f32;
    for (i, &l) in logits.iter().enumerate() {
        if allowed[i] {
            let e = (l - m).exp();
            out[i] = e;
            s += e;
        }
    }
    if s > 0.0 {
        for v in out.iter_mut() {
            *v /= s;
        }
    }
    out
}

#[allow(dead_code)]
fn logsumexp_masked(logits: &[f32], allowed: &[bool]) -> f32 {
    let mut m = f32::NEG_INFINITY;
    for (i, &l) in logits.iter().enumerate() {
        if allowed[i] {
            m = m.max(l);
        }
    }
    if !m.is_finite() {
        return f32::NEG_INFINITY;
    }
    let mut s = 0f32;
    for (i, &l) in logits.iter().enumerate() {
        if allowed[i] {
            s += (l - m).exp();
        }
    }
    m + s.ln()
}

// ===========================================================================
// §2.2 · outcome distribution primitives
// ===========================================================================

/// The 9 fixed heart distributions `p_k` (§2.2 step 4).
pub fn heart_distributions() -> [[f32; 4]; 9] {
    let mut p = [[0f32; 4]; 9];
    p[0] = [0.25, 0.25, 0.25, 0.25];
    for s in 0..4 {
        for j in 0..4 {
            p[1 + s][j] = if j == s { 0.70 } else { 0.10 };
            p[5 + s][j] = if j == s { 0.04 } else { 0.32 };
        }
    }
    p
}

pub fn log_factorial_table() -> [f32; 14] {
    let mut t = [0f32; 14];
    for n in 1..14 {
        t[n] = t[n - 1] + (n as f32).ln();
    }
    t
}

/// Multinomial log-PMF of residual `d` (sum must equal `r`), `-inf` if invalid.
pub fn multinomial_log_pmf(d: [i32; 4], r: u8, p: [f32; 4]) -> f32 {
    let lf = log_factorial_table();
    if d.iter().any(|&x| x < 0) || d.iter().sum::<i32>() != r as i32 {
        return f32::NEG_INFINITY;
    }
    let mut v = lf[r as usize];
    for s in 0..4 {
        v -= lf[d[s] as usize];
        if d[s] > 0 {
            v += (d[s] as f32) * p[s].ln();
        }
    }
    v
}

/// `M[b,q,k]`: probability of a non-moon under `p_k` (§2.2 step 5).
/// A moon needs every heart with seat `q`: possible only if all committed
/// hearts `b` already belong to `q`, with probability `p_k[q]^R`.
pub fn nonmoon_prob(b: [u8; 4], q: usize, r: u8, p: [f32; 4]) -> f32 {
    for s in 0..4 {
        if s != q && b[s] > 0 {
            return 1.0;
        }
    }
    1.0 - p[q].powi(r as i32)
}

/// Publicly derived outcome context (§2.2 steps 2–3), relative seats.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct OutcomeContext {
    pub h: [u8; 4],                        // completed-trick hearts by rel seat
    pub queen_completed: Option<usize>,   // rel seat, if captured in a completed trick
    pub table_hearts: u8,                 // bundled tabled hearts (or ALL uncaptured if final trick)
    pub queen_bundled: bool,              // queen is on the table (or bundled in the final trick)
    pub candidate_w: [bool; 4],           // possible winners of the penalty bundle
    pub is_final_trick: bool,
}

impl OutcomeContext {
    pub fn new(
        h: [u8; 4],
        queen_completed: Option<usize>,
        table_hearts: u8,
        queen_bundled: bool,
        candidate_w: [bool; 4],
        is_final_trick: bool,
    ) -> Self {
        Self { h, queen_completed, table_hearts, queen_bundled, candidate_w, is_final_trick }
    }

    pub fn bundled_b(&self, w: usize) -> [u8; 4] {
        let mut b = self.h;
        b[w] = b[w].saturating_add(self.table_hearts);
        b
    }

    /// Residual hearts still to distribute AFTER bundling: `R = 13 - sum(b)`.
    pub fn residual_r(&self) -> u8 {
        13u8.saturating_sub(self.h.iter().sum::<u8>().saturating_add(self.table_hearts))
    }

    pub fn allowed_q(&self, w: usize, q: usize) -> bool {
        if let Some(qc) = self.queen_completed {
            return q == qc;
        }
        if self.queen_bundled {
            return q == w;
        }
        true
    }

    /// Moon eligibility, computed BEFORE masking normal components (§2.2 step 5):
    /// moon `s` feasible iff some allowed `(w,q=s)` has all committed hearts in
    /// `b_w` belonging to `s` (remaining hearts can then all go to `s`).
    pub fn moon_eligible(&self) -> [bool; 4] {
        let mut out = [false; 4];
        for s in 0..4 {
            for w in 0..4 {
                if !self.candidate_w[w] || !self.allowed_q(w, s) {
                    continue;
                }
                let b = self.bundled_b(w);
                if b.iter().enumerate().all(|(j, &v)| j == s || v == 0) {
                    out[s] = true;
                    break;
                }
            }
        }
        out
    }

    /// If all penalties are awarded (single possible raw outcome), return it.
    pub fn deterministic_raw(&self) -> Option<[u8; 4]> {
        // All penalties awarded: no residual hearts and the queen is captured
        // or bundled with the tabled penalties.
        if self.residual_r() != 0 || (self.queen_completed.is_none() && !self.queen_bundled) {
            return None;
        }
        let r = self.residual_r();
        // possible (b,q) pairs
        let mut seen: Option<([u8; 4], usize)> = None;
        for w in 0..4 {
            if !self.candidate_w[w] {
                continue;
            }
            let b = self.bundled_b(w);
            for q in 0..4 {
                if !self.allowed_q(w, q) {
                    continue;
                }
                // residual hearts can reach this (b,q) iff at least one d for
                // some k has positive support (all p_k > 0, so always possible)
                // and, for the normal branch, the outcome is not excluded by
                // moon-conditioning handled by the caller. The raw pair set:
                match seen {
                    None => seen = Some((b, q)),
                    Some(prev) if prev != (b, q) => return None,
                    _ => {}
                }
            }
        }
        let _ = r;
        seen.map(|(b, q)| {
            let mut raw = b;
            raw[q] += 13;
            raw
        })
    }
}

fn trick_winner(leader: usize, cards: &[Card]) -> usize {
    let lead_suit = cards[0].suit();
    let mut best = leader;
    let mut best_rank = cards[0].rank_u8();
    for (i, &c) in cards.iter().enumerate().skip(1) {
        if c.suit() == lead_suit && c.rank_u8() > best_rank {
            best_rank = c.rank_u8();
            best = (leader + i) & 3;
        }
    }
    best
}

/// Derive the outcome context from a `PlayerView` (relative seats).
pub fn outcome_context_from_view(view: &PlayerView) -> OutcomeContext {
    let seat = view.seat;
    let rel = |abs: usize| (abs + 4 - seat) & 3;
    // h = completed-trick HEARTS only (hand_points also counts the queen's 13).
    let mut h = [0u8; 4];
    let mut queen_completed: Option<usize> = None;
    for t in 0..(view.history_len as usize) {
        let tr = &view.history[t];
        let w = rel(tr.winner as usize);
        h[w] += tr.cards.iter().filter(|c| c.is_heart()).count() as u8;
        if tr.cards.iter().any(|c| c.is_queen_spades()) {
            queen_completed = Some(w);
        }
    }
    let trick_len = view.trick_len as usize;
    let table_cards: Vec<Card> = (0..trick_len).map(|i| view.trick_cards[i]).collect();
    let table_hearts: u8 = table_cards.iter().filter(|c| c.is_heart()).count() as u8;
    let table_qs = table_cards.iter().any(|c| c.is_queen_spades());
    let is_final = view.trick_idx == 12;
    let mut ctx = build_context(h, queen_completed, table_hearts, table_qs, trick_len, view.trick_leader, seat, is_final);
    // precise candidate set when a penalty is on the table (or final trick):
    // current winner ∪ seats yet to play.
    if trick_len > 0 && (table_hearts > 0 || table_qs || is_final) {
        let mut cand = [false; 4];
        if let Some((w, _, _)) = view.current_trick_status() {
            cand[rel(w)] = true;
        }
        for i in 0..(4usize.saturating_sub(trick_len)) {
            cand[rel((view.trick_leader + trick_len + i) & 3)] = true;
        }
        ctx.candidate_w = cand;
    }
    ctx
}

fn build_context(
    h: [u8; 4],
    queen_completed: Option<usize>,
    table_hearts: u8,
    table_qs: bool,
    trick_len: usize,
    trick_leader_abs: usize,
    seat: usize,
    is_final: bool,
) -> OutcomeContext {
    let rel = |abs: usize| (abs + 4 - seat) & 3;
    let uncaptured_hearts = 13u8.saturating_sub(h.iter().sum());
    let mut candidate_w = [false; 4];
    let (eff_hearts, queen_bundled) = if is_final {
        // bundle ALL uncaptured penalties with the final winner
        let qb = queen_completed.is_none();
        let eff = uncaptured_hearts;
        if trick_len == 0 {
            candidate_w = [true; 4];
        } else {
            // winner + seats yet to play (larger public set, V1)
            let winner_abs = {
                // recompute from table: caller passes leader; winner unknown here
                // -> use all seats still able to act plus leader if not excluded.
                // We approximate with winner ∪ remaining ∪ {leader} is too wide;
                // instead the from_view/from_obs paths set candidates precisely
                // via the table winner. This generic path keeps leader+remaining.
                trick_leader_abs
            };
            let _ = winner_abs;
            for i in 0..(4 - trick_len) {
                candidate_w[rel((trick_leader_abs + trick_len + i) & 3)] = true;
            }
            candidate_w[rel(trick_leader_abs)] = true;
        }
        (eff, qb)
    } else if table_hearts == 0 && !table_qs {
        candidate_w[0] = true; // dummy w=0, nothing bundled
        (0, false)
    } else {
        (table_hearts, table_qs)
    };
    let _ = seat;
    OutcomeContext::new(h, queen_completed, eff_hearts, queen_bundled, candidate_w, is_final)
}

/// Derive the outcome context from the canonical observation alone.
pub fn outcome_context_from_obs(obs: &CanonicalObs) -> OutcomeContext {
    // h is completed HEARTS (globals 34..37 are total raw points, incl. queen).
    let mut h = [0u8; 4];
    // played cards by ordinal
    let l = obs.played_count();
    let completed = (l / 4) * 4;
    let mut by_ord = [255u8; 52];
    let mut actor_of = [0usize; 53];
    for c in 0..52 {
        let o = obs.cards[c][3] as usize;
        if o > 0 {
            by_ord[o] = c as u8;
            actor_of[o] = (obs.cards[c][4] as usize).saturating_sub(1);
        }
    }
    let mut queen_completed: Option<usize> = None;
    let mut t = 1usize;
    while t + 3 <= completed {
        let cards: Vec<Card> = (t..t + 4).map(|o| Card(by_ord[o])).collect();
        let leader = actor_of[t];
        let w = trick_winner(leader, &cards);
        h[w] += cards.iter().filter(|c| c.is_heart()).count() as u8;
        if cards.iter().any(|c| c.is_queen_spades()) {
            queen_completed = Some(w);
        }
        t += 4;
    }
    let table_cards: Vec<Card> = if l > completed {
        (completed + 1..=l).map(|o| Card(by_ord[o])).collect()
    } else {
        Vec::new()
    };
    let table_hearts: u8 = table_cards.iter().filter(|c| c.is_heart()).count() as u8;
    let table_qs = table_cards.iter().any(|c| c.is_queen_spades());
    let is_final = obs.globals[45] == 12;
    let trick_len = table_cards.len();
    let leader = obs.globals[44] as usize; // relative (4 = unavailable)
    let leader = if leader > 3 { 0 } else { leader };

    let mut ctx = build_context(h, queen_completed, table_hearts, table_qs, trick_len, leader, 0, is_final);
    // precise candidate set when a penalty is on the table (non-final):
    // current winner ∪ seats yet to play.
    if !is_final && (table_hearts > 0 || table_qs) {
        let mut cand = [false; 4];
        if obs.globals[52] <= 3 {
            cand[obs.globals[52] as usize] = true;
        }
        for i in 0..(4usize.saturating_sub(trick_len)) {
            cand[(leader + trick_len + i) & 3] = true;
        }
        ctx.candidate_w = cand;
    }
    // final-trick mid-trick: winner ∪ remaining (precise)
    if is_final && trick_len > 0 {
        let mut cand = [false; 4];
        if obs.globals[52] <= 3 {
            cand[obs.globals[52] as usize] = true;
        }
        for i in 0..(4usize.saturating_sub(trick_len)) {
            cand[(leader + trick_len + i) & 3] = true;
        }
        ctx.candidate_w = cand;
    }
    ctx
}

/// Refine the view-derived context with the exact current winner (the generic
/// `build_context` cannot see it). Called by `outcome_context_from_view`'s
/// callers that need precision; `from_view` already unions leader+remaining
/// for the final trick, which is a superset of winner ∪ remaining.
pub fn outcome_context_from_view_precise(view: &PlayerView) -> OutcomeContext {
    let mut ctx = outcome_context_from_view(view);
    let trick_len = view.trick_len as usize;
    let seat = view.seat;
    let rel = |abs: usize| (abs + 4 - seat) & 3;
    let has_penalty_on_table = ctx.table_hearts > 0 || ctx.queen_bundled && view.trick_len > 0;
    if trick_len > 0 && (has_penalty_on_table || ctx.is_final_trick) {
        let mut cand = [false; 4];
        if let Some((w, _, _)) = view.current_trick_status() {
            cand[rel(w)] = true;
        }
        for i in 0..(4usize.saturating_sub(trick_len)) {
            cand[rel((view.trick_leader + trick_len + i) & 3)] = true;
        }
        ctx.candidate_w = cand;
    }
    ctx
}

#[derive(Clone, Debug)]
pub struct OutcomeDistribution {
    pub normal_prob: f32,
    pub moon_prob: [f32; 4],
    /// alpha over the 144 components (0 for masked components).
    pub alpha: [f32; 144],
}

impl OutcomeDistribution {
    pub fn total_mass(&self) -> f32 {
        self.normal_prob + self.moon_prob.iter().sum::<f32>()
    }
}

/// Structured mixture (§2.2): softmax over 5 classes (masked) then softmax
/// over surviving normal components (`M>0`, allowed `(w,q)`).
pub fn outcome_distribution(
    class_logits: &[f32; 5],
    component_logits: &[f32; 144],
    ctx: &OutcomeContext,
) -> OutcomeDistribution {
    let p = heart_distributions();
    let r = ctx.residual_r();

    // deterministic all-penalties-awarded shortcut
    if let Some(raw) = ctx.deterministic_raw() {
        let mut out = OutcomeDistribution { normal_prob: 0.0, moon_prob: [0.0; 4], alpha: [0.0; 144] };
        if let Some(s) = crate::core::moon_shooter_of(raw) {
            out.moon_prob[s] = 1.0;
        } else {
            out.normal_prob = 1.0;
            // put alpha on the (b,q,k=0) component matching the raw outcome
            for w in 0..4 {
                if !ctx.candidate_w[w] {
                    continue;
                }
                let b = ctx.bundled_b(w);
                for q in 0..4 {
                    if ctx.allowed_q(w, q) {
                        let mut rr = b;
                        rr[q] += 13;
                        if rr == raw {
                            out.alpha[component_index(w, q, 0)] = 1.0;
                            return out;
                        }
                    }
                }
            }
        }
        return out;
    }

    // component masks
    let mut comp_allowed = [false; 144];
    let mut any_comp = false;
    for w in 0..4 {
        if !ctx.candidate_w[w] {
            continue;
        }
        let b = ctx.bundled_b(w);
        for q in 0..4 {
            if !ctx.allowed_q(w, q) {
                continue;
            }
            for k in 0..9 {
                let m = nonmoon_prob(b, q, r, p[k]);
                if m > 0.0 {
                    comp_allowed[component_index(w, q, k)] = true;
                    any_comp = true;
                }
            }
        }
    }
    let moon_elig = ctx.moon_eligible();
    let mut class_allowed = [false; 5];
    class_allowed[0] = any_comp;
    for s in 0..4 {
        class_allowed[1 + s] = moon_elig[s];
    }
    let class_probs = softmax_masked(class_logits, &class_allowed);
    let alpha = softmax_masked(component_logits, &comp_allowed);
    let mut alpha144 = [0f32; 144];
    alpha144.copy_from_slice(&alpha);
    OutcomeDistribution { normal_prob: class_probs[0], moon_prob: [class_probs[1], class_probs[2], class_probs[3], class_probs[4]], alpha: alpha144 }
}

// ===========================================================================
// §2.3 · utility expectation cache (2,380 states)
// ===========================================================================

#[inline(always)]
pub fn utility_u01(
    start_scores: [i16; 4],
    raw: [u8; 4],
    target: u16,
    rules_id: u32,
) -> [f32; 4] {
    let (objective, allow_moon) = rules_objective(rules_id);
    let u = hand_outcome_utility_with_rules(start_scores, raw, target, objective, allow_moon);
    [u[0] / 100.0, u[1] / 100.0, u[2] / 100.0, u[3] / 100.0]
}

/// All heart tuples with `sum <= max_sum`, ordered by increasing total then
/// lexicographic `(b0,b1,b2)` (b3 determined).
pub fn enumerate_heart_tuples(max_sum: u8) -> Vec<[u8; 4]> {
    let mut out = Vec::new();
    for total in 0..=max_sum {
        for b0 in 0..=total {
            for b1 in 0..=(total - b0) {
                for b2 in 0..=(total - b0 - b1) {
                    out.push([b0, b1, b2, total - b0 - b1 - b2]);
                }
            }
        }
    }
    out
}

/// Rotate a relative heavy/light component index to absolute seats:
/// uniform stays 0; heavy `1+s -> 1+((my+s)&3)`; light `5+s -> 5+((my+s)&3)`.
#[inline(always)]
pub fn rotate_component_index(k_rel: usize, my_seat: usize) -> usize {
    match k_rel {
        0 => 0,
        1..=4 => 1 + ((my_seat + (k_rel - 1)) & 3),
        _ => 5 + ((my_seat + (k_rel - 5)) & 3),
    }
}

#[derive(Clone, Debug)]
pub struct UtilityExpectationCache {
    pub start_scores: [i16; 4], // absolute seat order
    pub target_score: u16,
    pub rules_id: u32,
    pub tuples: Vec<[u8; 4]>,
    index_of: Vec<i32>,        // 14^4 dense lookup, -1 = absent
    succ: Vec<[i32; 4]>,       // successor tuple index per seat (or -1)
    m: Vec<f32>,               // [tuple][q][k]
    g: Vec<f32>,               // [tuple][q][k][seat_abs]
    pub moon_u01: [[f32; 4]; 4], // per absolute shooter: U01(S, 26 e_s) absolute
}

impl UtilityExpectationCache {
    pub fn key(&self) -> ([i16; 4], u16, u32) {
        (self.start_scores, self.target_score, self.rules_id)
    }

    pub fn new(start_scores: [i16; 4], target_score: u16, rules_id: u32) -> Self {
        let tuples = enumerate_heart_tuples(13);
        debug_assert_eq!(tuples.len(), 2380);
        let mut index_of = vec![-1i32; 14 * 14 * 14 * 14];
        let idx = |b: [u8; 4]| -> usize {
            (((b[0] as usize) * 14 + b[1] as usize) * 14 + b[2] as usize) * 14 + b[3] as usize
        };
        for (i, &b) in tuples.iter().enumerate() {
            index_of[idx(b)] = i as i32;
        }
        let mut succ = vec![[-1i32; 4]; tuples.len()];
        for (i, &b) in tuples.iter().enumerate() {
            for s in 0..4 {
                let mut nb = b;
                nb[s] += 1;
                if nb[s] <= 13 {
                    succ[i][s] = index_of[idx(nb)];
                }
            }
        }
        let n = tuples.len();
        let mut m = vec![0f32; n * 4 * 9];
        let mut g = vec![0f32; n * 4 * 9 * 4];
        let p = heart_distributions();
        // terminal utility per (tuple,q) computed once, reused across k
        let mut term_u: Vec<[f32; 4]> = vec![[0.0; 4]; n * 4];
        for (i, &b) in tuples.iter().enumerate() {
            if b.iter().sum::<u8>() == 13 {
                for q in 0..4 {
                    let mut raw = b;
                    raw[q] += 13;
                    term_u[i * 4 + q] = utility_u01(start_scores, raw, target_score, rules_id);
                }
            }
        }
        // descending total order (tuples are ascending; iterate in reverse groups)
        for i in (0..n).rev() {
            let b = tuples[i];
            let sum: u8 = b.iter().sum();
            for q in 0..4 {
                for k in 0..9 {
                    let base = (i * 4 + q) * 9 + k;
                    if sum == 13 {
                        let mut raw = b;
                        raw[q] += 13;
                        let is_moon = raw.iter().filter(|&&v| v == 26).count() == 1
                            || raw.iter().filter(|&&v| v == 0).count() == 3 && raw.contains(&26);
                        // exact moon test: some seat has 26 and others 0
                        let moon = (0..4).any(|s| raw[s] == 26 && (0..4).all(|j| j == s || raw[j] == 0));
                        let _ = is_moon;
                        let mm = if moon { 0.0 } else { 1.0 };
                        m[base] = mm;
                        if mm > 0.0 {
                            let u = term_u[i * 4 + q];
                            for s in 0..4 {
                                g[base * 4 + s] = u[s];
                            }
                        }
                    } else {
                        let mut mm = 0f32;
                        let mut gg = [0f32; 4];
                        for s in 0..4 {
                            let si = succ[i][s];
                            debug_assert!(si >= 0);
                            let sb = (si as usize * 4 + q) * 9 + k;
                            let w = p[k][s];
                            mm += w * m[sb];
                            for j in 0..4 {
                                gg[j] += w * g[sb * 4 + j];
                            }
                        }
                        m[base] = mm;
                        for j in 0..4 {
                            g[base * 4 + j] = gg[j];
                        }
                    }
                }
            }
        }
        let mut moon_u01 = [[0f32; 4]; 4];
        for s in 0..4 {
            let mut raw = [0u8; 4];
            raw[s] = 26;
            moon_u01[s] = utility_u01(start_scores, raw, target_score, rules_id);
        }
        Self { start_scores, target_score, rules_id, tuples, index_of, succ, m, g, moon_u01 }
    }

    pub fn tuple_count(&self) -> usize {
        self.tuples.len()
    }

    /// Static successor table: tuple index of `b + e_s` per seat, or -1.
    pub fn successor(&self, b: [u8; 4], s: usize) -> Option<usize> {
        let i = self.tuple_index(b)?;
        let v = self.succ[i][s];
        if v < 0 { None } else { Some(v as usize) }
    }

    pub fn tuple_index(&self, b: [u8; 4]) -> Option<usize> {
        let i = (((b[0] as usize) * 14 + b[1] as usize) * 14 + b[2] as usize) * 14 + b[3] as usize;
        let v = self.index_of[i];
        if v < 0 { None } else { Some(v as usize) }
    }

    /// `(M, G)` in absolute seat order.
    pub fn component_abs(&self, b: [u8; 4], q: usize, k: usize) -> (f32, [f32; 4]) {
        let i = self.tuple_index(b).expect("b sum must be <= 13");
        let base = (i * 4 + q) * 9 + k;
        (self.m[base], [self.g[base * 4], self.g[base * 4 + 1], self.g[base * 4 + 2], self.g[base * 4 + 3]])
    }

    /// `(M, G)` rotated into the observer's relative seat order. `b_rel`,
    /// `q_rel`, `k_rel` are relative; the heavy/light index rotates too.
    pub fn component_relative(
        &self,
        b_rel: [u8; 4],
        q_rel: usize,
        k_rel: usize,
        my_seat: usize,
    ) -> (f32, [f32; 4]) {
        let mut b_abs = [0u8; 4];
        for r in 0..4 {
            b_abs[(my_seat + r) & 3] = b_rel[r];
        }
        let q_abs = (my_seat + q_rel) & 3;
        let k_abs = rotate_component_index(k_rel, my_seat);
        let (mm, gg) = self.component_abs(b_abs, q_abs, k_abs);
        let mut g_rel = [0f32; 4];
        for r in 0..4 {
            g_rel[r] = gg[(my_seat + r) & 3];
        }
        (mm, g_rel)
    }

    /// Moon utilities rotated to relative order, indexed by relative shooter.
    pub fn moon_utilities_relative(&self, my_seat: usize) -> [[f32; 4]; 4] {
        let mut out = [[0f32; 4]; 4];
        for r in 0..4 {
            let abs_u = self.moon_u01[(my_seat + r) & 3];
            for j in 0..4 {
                out[r][j] = abs_u[(my_seat + j) & 3];
            }
        }
        out
    }
}

/// Exact inference composition (§2.3):
/// `V = P_N * sum alpha * G/M + sum_s P_moon,s * U_moon[s]`, relative seats.
pub fn compose_value(
    class_logits: &[f32; 5],
    component_logits: &[f32; 144],
    ctx: &OutcomeContext,
    cache: &UtilityExpectationCache,
    my_seat: usize,
) -> [f32; 4] {
    let dist = outcome_distribution(class_logits, component_logits, ctx);
    let mut v = [0f32; 4];
    if dist.normal_prob > 0.0 {
        for w in 0..4 {
            if !ctx.candidate_w[w] {
                continue;
            }
            let b = ctx.bundled_b(w);
            for q in 0..4 {
                if !ctx.allowed_q(w, q) {
                    continue;
                }
                for k in 0..9 {
                    let a = dist.alpha[component_index(w, q, k)];
                    if a == 0.0 {
                        continue;
                    }
                    let (mm, gg) = cache.component_relative(b, q, k, my_seat);
                    if mm > 0.0 {
                        for j in 0..4 {
                            v[j] += dist.normal_prob * a * (gg[j] / mm);
                        }
                    }
                }
            }
        }
    }
    let moons = cache.moon_utilities_relative(my_seat);
    for s in 0..4 {
        if dist.moon_prob[s] > 0.0 {
            for j in 0..4 {
                v[j] += dist.moon_prob[s] * moons[s][j];
            }
        }
    }
    v
}

// ===========================================================================
// §2.1 · play network
// ===========================================================================

#[derive(Clone)]
pub struct PlayNet {
    pub bag: Layer,
    pub l1: Layer,
    pub l2: Layer,
    pub policy: Layer,
    pub value: Layer,
    pub rules_id: u32,
}

impl PlayNet {
    pub fn load(data: &[u8]) -> Result<Self, String> {
        let f = IhbnFile::load(data, MODEL_KIND_PLAY)?;
        if f.descriptors.len() != 5 {
            return Err("play: expected 5 descriptors (bag,linear1,linear2,policy,value)".into());
        }
        let bag = Layer::from_descriptor(&f, &f.descriptors[0])?;
        let l1 = Layer::from_descriptor(&f, &f.descriptors[1])?;
        let l2 = Layer::from_descriptor(&f, &f.descriptors[2])?;
        let policy = Layer::from_descriptor(&f, &f.descriptors[3])?;
        let value = Layer::from_descriptor(&f, &f.descriptors[4])?;
        bag.expect_dims(PLAY_BAG_ROWS, PLAY_BAG_D, "bag")?;
        l1.expect_dims(128, 144, "linear1")?;
        l2.expect_dims(96, 128, "linear2")?;
        policy.expect_dims(52, 96, "policy")?;
        value.expect_dims(NUM_VALUE_LOGITS, 96, "value")?;
        Ok(Self { bag, l1, l2, policy, value, rules_id: f.rules_id })
    }

    /// Shared trunk -> 96-dim CReLU features.
    pub fn trunk(&self, obs: &CanonicalObs) -> Vec<f32> {
        let rows = play_bag_rows(obs);
        let h = self.bag.bag(&rows);
        let h = self.l1.affine(&h, true);
        self.l2.affine(&h, true)
    }

    pub fn policy_logits_from_trunk(&self, z: &[f32]) -> [f32; 52] {
        let v = self.policy.affine(z, false);
        let mut out = [0f32; 52];
        out.copy_from_slice(&v);
        out
    }

    pub fn value_logits_from_trunk(&self, z: &[f32]) -> [f32; 149] {
        let v = self.value.affine(z, false);
        let mut out = [0f32; 149];
        out.copy_from_slice(&v);
        out
    }

    pub fn play_logits(&self, obs: &CanonicalObs) -> ([f32; 52], [f32; 149]) {
        let z = self.trunk(obs);
        (self.policy_logits_from_trunk(&z), self.value_logits_from_trunk(&z))
    }

    /// Hot path for opponent rollouts: policy head only, no value head and no
    /// outcome composition (§2.1).
    pub fn policy_only(&self, obs: &CanonicalObs) -> PolicyOutput {
        let z = self.trunk(obs);
        let logits = self.policy_logits_from_trunk(&z);
        let mask = obs.legal_mask();
        let allowed: Vec<bool> = (0..52).map(|c| mask & (1u64 << c) != 0).collect();
        let probs = softmax_masked(&logits, &allowed);
        let best = argmax_masked(&logits, &allowed);
        let mut p = [0f32; 52];
        p.copy_from_slice(&probs);
        PolicyOutput { logits, probs: p, best_card: best }
    }

    /// Full path: policy + composed value (relative seats).
    pub fn policy_value(
        &self,
        obs: &CanonicalObs,
        cache: &UtilityExpectationCache,
        my_seat: usize,
    ) -> PlayValueOutput {
        let z = self.trunk(obs);
        let logits = self.policy_logits_from_trunk(&z);
        let mask = obs.legal_mask();
        let allowed: Vec<bool> = (0..52).map(|c| mask & (1u64 << c) != 0).collect();
        let probs = softmax_masked(&logits, &allowed);
        let mut p = [0f32; 52];
        p.copy_from_slice(&probs);
        let vlogits = self.value_logits_from_trunk(&z);
        let mut class = [0f32; 5];
        class.copy_from_slice(&vlogits[..5]);
        let mut comp = [0f32; 144];
        comp.copy_from_slice(&vlogits[5..]);
        let ctx = outcome_context_from_obs(obs);
        let value = compose_value(&class, &comp, &ctx, cache, my_seat);
        PlayValueOutput { policy_probs: p, policy_logits: logits, value_logits: vlogits, value_rel: value }
    }
}

#[derive(Clone, Debug)]
pub struct PolicyOutput {
    pub logits: [f32; 52],
    pub probs: [f32; 52],
    pub best_card: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct PlayValueOutput {
    pub policy_probs: [f32; 52],
    pub policy_logits: [f32; 52],
    pub value_logits: [f32; 149],
    pub value_rel: [f32; 4],
}

fn argmax_masked(logits: &[f32], allowed: &[bool]) -> Option<usize> {
    let mut best: Option<usize> = None;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &l) in logits.iter().enumerate() {
        if allowed[i] && (best.is_none() || l > best_v) {
            best = Some(i);
            best_v = l;
        }
    }
    best
}

// ===========================================================================
// §3 · 286-pass ranker
// ===========================================================================

/// Lexicographic triple enumeration by position in the ascending 13-card hand:
/// `i=0..10, j=i+1..11, k=j+1..12`.
pub fn pass_triples() -> [[usize; 3]; NUM_TRIPLES] {
    let mut out = [[0usize; 3]; NUM_TRIPLES];
    let mut n = 0usize;
    for i in 0..=10 {
        for j in (i + 1)..=11 {
            for k in (j + 1)..=12 {
                out[n] = [i, j, k];
                n += 1;
            }
        }
    }
    debug_assert_eq!(n, NUM_TRIPLES);
    out
}

/// The 16 exact binary interaction features `f(T)` (§3).
pub fn interaction_features(hand: &[u8; 13], triple: [usize; 3]) -> [f32; 16] {
    let mut in_t = [false; 13];
    for &p in &triple {
        in_t[p] = true;
    }
    let card = |pos: usize| hand[pos] as usize;
    let suit_of = |c: usize| c / 13;
    let mut count_h = [0i32; 4];
    let mut count_k = [0i32; 4];
    for pos in 0..13 {
        let s = suit_of(card(pos));
        count_h[s] += 1;
        if !in_t[pos] {
            count_k[s] += 1;
        }
    }
    let t_cards: Vec<usize> = triple.iter().map(|&p| card(p)).collect();
    let k_cards: Vec<usize> = (0..13).filter(|&p| !in_t[p]).map(|p| card(p)).collect();
    let mut f = [0f32; 16];
    for s in 0..4 {
        f[s] = f32::from(count_h[s] > 0 && count_k[s] == 0);
        f[4 + s] = f32::from(count_h[s] >= 2 && count_k[s] == 1);
    }
    let qs = 36usize;
    let spades_below_q_in = |set: &[usize]| set.iter().filter(|&&c| c >= 26 && c < 36).count();
    f[8] = f32::from(k_cards.contains(&qs) && spades_below_q_in(&k_cards) == 0);
    f[9] = f32::from(k_cards.contains(&qs) && spades_below_q_in(&k_cards) == 1);
    f[10] = f32::from(t_cards.contains(&qs) && (t_cards.contains(&37) || t_cards.contains(&38)));
    f[11] = f32::from(t_cards.contains(&qs) && spades_below_q_in(&t_cards) > 0);
    f[12] = f32::from(t_cards.contains(&37) && t_cards.contains(&38));
    f[13] = f32::from(t_cards.iter().filter(|&&c| c >= 39).count() >= 2);
    let big_hearts = [49usize, 50, 51];
    f[14] = f32::from(t_cards.iter().filter(|c| big_hearts.contains(c)).count() >= 2);
    f[15] = f32::from(t_cards.iter().all(|&c| suit_of(c) == suit_of(t_cards[0])));
    f
}

#[derive(Clone)]
pub struct PassRankerNet {
    pub bag: Layer,
    pub context: Layer,
    pub single: Layer,
    pub interaction: Layer,
    pub pair: Layer,
    pub rules_id: u32,
}

#[derive(Clone, Debug)]
pub struct PassScores {
    pub scores: [f32; NUM_TRIPLES],
    pub best_index: usize,
    pub best_triple: [usize; 3], // positions in the ascending hand
    pub best_cards: [u8; 3],    // global card ids
}

impl PassRankerNet {
    pub fn load(data: &[u8]) -> Result<Self, String> {
        let f = IhbnFile::load(data, MODEL_KIND_PASS)?;
        if f.descriptors.len() != 5 {
            return Err("pass: expected 5 descriptors (bag,context,single,interaction,pair)".into());
        }
        let bag = Layer::from_descriptor(&f, &f.descriptors[0])?;
        let context = Layer::from_descriptor(&f, &f.descriptors[1])?;
        let single = Layer::from_descriptor(&f, &f.descriptors[2])?;
        let interaction = Layer::from_descriptor(&f, &f.descriptors[3])?;
        let pair = Layer::from_descriptor(&f, &f.descriptors[4])?;
        bag.expect_dims(PASS_BAG_ROWS, PASS_BAG_D, "bag")?;
        context.expect_dims(128, 64, "context")?;
        single.expect_dims(52, 128, "single")?;
        interaction.expect_dims(16, 128, "interaction")?;
        pair.expect_dims(PAIR_MATRIX_ROWS, 128, "pair")?;
        Ok(Self { bag, context, single, interaction, pair, rules_id: f.rules_id })
    }

    pub fn trunk(&self, obs: &CanonicalObs) -> Vec<f32> {
        let rows = pass_bag_rows(obs);
        let h = self.bag.bag(&rows);
        self.context.affine(&h, true) // z
    }

    /// Gathered pair scores for the 78 pairs of this hand, in `(i,j)` position
    /// order. Only 78 rows of the `3*1326` matrix are touched (§3).
    pub fn pair_scores_gathered(&self, z: &[f32], hand: &[u8; 13], dir: usize) -> [f32; NUM_PAIRS] {
        let qz = quantize_row(z);
        let mut out = [0f32; NUM_PAIRS];
        let mut n = 0usize;
        for i in 0..13 {
            for j in (i + 1)..13 {
                let row = pair_row(dir, hand[i] as usize, hand[j] as usize);
                out[n] = self.pair.affine_row(row, &qz);
                n += 1;
            }
        }
        out
    }

    /// Full `3*1326` reference matmul (test/parity only).
    pub fn pair_scores_full(&self, z: &[f32]) -> Vec<f32> {
        self.pair.affine(z, false)
    }

    pub fn score_all(&self, obs: &CanonicalObs) -> PassScores {
        let hand_vec = obs.hand_cards();
        debug_assert_eq!(hand_vec.len(), 13, "pass ranker needs a 13-card hand");
        let mut hand = [0u8; 13];
        for (i, &c) in hand_vec.iter().enumerate() {
            hand[i] = c;
        }
        self.score_all_from_hand(&hand, obs)
    }

    pub fn score_all_from_hand(&self, hand: &[u8; 13], obs: &CanonicalObs) -> PassScores {
        let dir = obs.pass_dir() as usize;
        let z = self.trunk(obs);
        let a = self.single.affine(&z, false); // a[card]
        let g = self.interaction.affine(&z, false); // g[16]
        let pairs = self.pair_scores_gathered(&z, hand, dir);
        // pair score by hand positions
        let mut pair_of = [[0f32; 13]; 13];
        let mut n = 0usize;
        for i in 0..13 {
            for j in (i + 1)..13 {
                pair_of[i][j] = pairs[n];
                pair_of[j][i] = pairs[n];
                n += 1;
            }
        }
        let triples = pass_triples();
        let mut scores = [0f32; NUM_TRIPLES];
        let mut best_index = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (t, &triple) in triples.iter().enumerate() {
            let [i, j, k] = triple;
            let f = interaction_features(hand, triple);
            let mut s = a[hand[i] as usize] + a[hand[j] as usize] + a[hand[k] as usize]
                + pair_of[i][j]
                + pair_of[i][k]
                + pair_of[j][k];
            for m in 0..16 {
                s += g[m] * f[m];
            }
            scores[t] = s;
            if s > best_v {
                best_v = s;
                best_index = t;
            }
        }
        let bt = triples[best_index];
        PassScores {
            scores,
            best_index,
            best_triple: bt,
            best_cards: [hand[bt[0]], hand[bt[1]], hand[bt[2]]],
        }
    }
}

// ===========================================================================
// Bot wrapper
// ===========================================================================

pub struct NnueBot {
    pub play: Option<PlayNet>,
    pub pass: Option<PassRankerNet>,
    cache: Mutex<Option<UtilityExpectationCache>>,
}

impl NnueBot {
    pub fn new(play: Option<PlayNet>, pass: Option<PassRankerNet>) -> Self {
        Self { play, pass, cache: Mutex::new(None) }
    }
    pub fn empty() -> Self {
        Self::new(None, None)
    }
    pub fn from_bytes(play: Option<&[u8]>, pass: Option<&[u8]>) -> Result<Self, String> {
        let play = match play {
            Some(b) => Some(PlayNet::load(b)?),
            None => None,
        };
        let pass = match pass {
            Some(b) => Some(PassRankerNet::load(b)?),
            None => None,
        };
        Ok(Self::new(play, pass))
    }
    pub fn rules_id(&self) -> u32 {
        self.play.as_ref().map(|p| p.rules_id).unwrap_or(0)
    }
    /// Build (once per score/target/rules key) and retain the utility cache.
    /// Deliberately does not clone the 1.7 MB cache out of the mutex.
    fn ensure_cache(&self, view: &PlayerView) {
        let key = (view.match_scores, view.target_score, self.rules_id());
        let mut guard = self.cache.lock().unwrap();
        let need = match &*guard {
            Some(c) => c.key() != key,
            None => true,
        };
        if need {
            *guard = Some(UtilityExpectationCache::new(key.0, key.1, key.2));
        }
    }
}

impl Bot for NnueBot {
    fn name(&self) -> &str {
        "nnue"
    }

    fn choose_pass(
        &self,
        seat: usize,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
    ) -> [Card; 3] {
        if pass_dir != PassDirection::Hold {
            if let Some(net) = &self.pass {
                let obs = encode_prepass(hand, seat, pass_dir, match_scores, target_score);
                let s = net.score_all(&obs);
                return [Card(s.best_cards[0]), Card(s.best_cards[1]), Card(s.best_cards[2])];
            }
        }
        crate::bots::GreedyBot.choose_pass(seat, hand, pass_dir, match_scores, target_score)
    }

    fn choose_play(&self, view: &PlayerView) -> Card {
        let legal = view.legal_moves();
        if legal.len() == 1 {
            return legal.first().unwrap();
        }
        if let Some(net) = &self.play {
            let obs = encode_view_play(view);
            // policy_only hot path; value head is not needed to pick the card.
            let out = net.policy_only(&obs);
            if let Some(c) = out.best_card {
                let card = Card(c as u8);
                if legal.contains(card) {
                    return card;
                }
            }
            // keep the cache warm so a later value query on this seat is hot
            self.ensure_cache(view);
        }
        crate::bots::GreedyBot.choose_play(view)
    }
}

// ===========================================================================
// tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    // deterministic xorshift64* rng (no external state)
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn f32(&mut self) -> f32 {
            ((self.next() >> 40) as f32) / (1u64 << 24) as f32 * 2.0 - 1.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % (n as u64)) as usize
        }
    }

    fn random_layer(rng: &mut Rng, rows: usize, cols: usize, is_bag: bool) -> Layer {
        let q: Vec<i8> = (0..rows * cols).map(|_| (rng.f32() * 60.0) as i8).collect();
        Layer {
            rows,
            cols,
            is_bag,
            q,
            scale: vec![0.01f32; if is_bag { cols } else { rows }],
            bias: (0..if is_bag { cols } else { rows }).map(|_| rng.f32() * 0.02).collect(),
        }
    }

    fn random_play_net(seed: u64) -> PlayNet {
        let mut rng = Rng(seed);
        PlayNet {
            bag: random_layer(&mut rng, PLAY_BAG_ROWS, 144, true),
            l1: random_layer(&mut rng, 128, 144, false),
            l2: random_layer(&mut rng, 96, 128, false),
            policy: random_layer(&mut rng, 52, 96, false),
            value: random_layer(&mut rng, 149, 96, false),
            rules_id: RULES_PLAYOK75,
        }
    }
    fn random_pass_net(seed: u64) -> PassRankerNet {
        let mut rng = Rng(seed);
        PassRankerNet {
            bag: random_layer(&mut rng, PASS_BAG_ROWS, 64, true),
            context: random_layer(&mut rng, 128, 64, false),
            single: random_layer(&mut rng, 52, 128, false),
            interaction: random_layer(&mut rng, 16, 128, false),
            pair: random_layer(&mut rng, PAIR_MATRIX_ROWS, 128, false),
            rules_id: RULES_PLAYOK75,
        }
    }

    fn test_cache() -> &'static UtilityExpectationCache {
        static CACHE: OnceLock<UtilityExpectationCache> = OnceLock::new();
        CACHE.get_or_init(|| UtilityExpectationCache::new([70, -10, 85, 74], 75, RULES_PLAYOK75))
    }

    fn test_view() -> PlayerView {
        let hand = CardSet(Card::parse("2C").unwrap().bit()
            | Card::parse("5C").unwrap().bit()
            | Card::parse("9D").unwrap().bit()
            | Card::parse("JC").unwrap().bit());
        let mut history = [crate::core::CompletedTrick::default(); 13];
        // trick 0: seat0 2C, seat1 5D, seat2 9H, seat3 QS -> winner seat3 (QS not lead suit; 5D wins? lead clubs, 2C only club -> seat0 wins) -> use plain winner 0
        history[0] = crate::core::CompletedTrick {
            leader: 0,
            winner: 0,
            points: 14,
            cards: [Card::parse("2C").unwrap(), Card::parse("5D").unwrap(), Card::parse("9H").unwrap(), Card::QUEEN_SPADES],
        };
        PlayerView {
            seat: 0,
            hand,
            initial_hand: hand,
            pass_dir: PassDirection::Left,
            passed_out: CardSet::from_card(Card::parse("AH").unwrap()),
            passed_to: Some(1),
            received: CardSet::from_card(Card::parse("3S").unwrap()),
            received_from: Some(3),
            played: CardSet::FULL.difference(hand),
            played_by: [CardSet::EMPTY; 4],
            void_mask: [0, 0b0100, 0, 0],
            hand_sizes: [4, 3, 3, 2],
            only_penalty_trick0: [false, true, false, false],
            trick_idx: 3,
            trick_leader: 3,
            trick_cards: [Card::parse("7H").unwrap(), Card::parse("KD").unwrap(), Card::TWO_CLUBS, Card::TWO_CLUBS],
            trick_len: 1,
            hearts_broken: true,
            hand_points: [14, 0, 0, 0],
            match_scores: [-10, 40, 52, 60],
            target_score: 75,
            objective: MatchObjective::PlayOkPairwise,
            allow_moon_minus_26: true,
            history,
            history_len: 1,
        }
    }

    #[test]
    fn bag_row_counts_match_spec() {
        assert_eq!(PLAY_BAG_ROWS, 14270);
        assert_eq!(PASS_BAG_ROWS, 2934);
        // joint history table alone: 52*52*4*144
        assert_eq!(52 * 52 * 4 * 144, 1_557_504);
        let goff = global_table_offsets();
        assert_eq!(goff[53] + global_table_rows(53), 2882);
        assert_eq!(global_table_rows(50), 1, "rules id is category zero");
    }

    #[test]
    fn encode_view_fields() {
        let v = test_view();
        let obs = encode_view_play(&v);
        // scores relative: seat0 first, -10 -> 32758 = 0x7FF6 -> bytes F6 7F
        assert_eq!(obs.globals[0], 0xF6);
        assert_eq!(obs.globals[1], 0x7F);
        assert_eq!(obs.globals[8], 75);
        assert_eq!(obs.phase(), 1);
        assert_eq!(obs.pass_dir(), 0);
        assert_eq!(obs.globals[34], 14, "completed hearts of seat0");
        assert_eq!(obs.globals[26 + 1], 1, "only-penalty trick0 for rel seat1");
        // played ordinal of 2C = 1, actor rel 0 -> col4 = 1
        assert_eq!(obs.cards[0][3], 1);
        assert_eq!(obs.cards[0][4], 1);
        // QS played ordinal 4
        assert_eq!(obs.cards[36][3], 4);
        // known outbound AH (card 51): col1=1, domain singleton for recipient rel1 -> bit0 = 1
        assert_eq!(obs.cards[51][1], 1);
        assert_eq!(obs.cards[51][6], 1);
        // hand card 2C has col0
        assert_eq!(obs.cards[0][0], 1);
        // current table points: 7H is 1 heart
        assert_eq!(obs.globals[53], 1);
        // bag rows: contains global rows and joint rows, count sane
        let rows = play_bag_rows(&obs);
        assert!(rows.len() > 54);
        assert!(rows.iter().all(|&r| r < PLAY_BAG_ROWS));
    }

    #[test]
    fn encode_prepass_is_pass_phase() {
        let hand = CardSet::FULL.difference(CardSet(0x1_FFFF_FFFF_FFFFu64 & !0u64)); // placeholder replaced below
        let _ = hand;
        let mut bits = 0u64;
        for c in [0u8, 5, 9, 13, 20, 26, 30, 33, 39, 44, 48, 50, 51] {
            bits |= 1u64 << c;
        }
        let obs = encode_prepass(CardSet(bits), 2, PassDirection::Across, [10, 20, 30, 40], 100);
        assert_eq!(obs.phase(), 0);
        assert_eq!(obs.pass_dir(), 2);
        for c in 0..52 {
            assert_eq!(obs.cards[c][5], 0, "col5 zero at pass time");
            assert_eq!(obs.cards[c][6], 0, "col6 zero pre-pass");
        }
        assert_eq!(obs.globals[30], 13);
        assert_eq!(obs.hand_cards().len(), 13);
        let rows = pass_bag_rows(&obs);
        assert!(rows.iter().all(|&r| r < PASS_BAG_ROWS));
    }

    #[test]
    fn ihbn_loader_rejects_bad_inputs() {
        assert!(IhbnFile::load(b"nope", 2).is_err());
        assert!(IhbnFile::load(&[0u8; 64], 2).is_err());
        assert!(IhbnFile::load(&[0u8; 64], 3).is_err());
    }

    #[test]
    fn heart_distributions_sum_to_one() {
        for p in heart_distributions() {
            assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
            assert!(p.iter().all(|&x| x > 0.0));
        }
    }

    #[test]
    fn outcome_total_mass_all_cases() {
        let mut rng = Rng(12345);
        let contexts: Vec<OutcomeContext> = vec![
            // nothing on table, queen free
            OutcomeContext::new([3, 2, 1, 0], None, 0, false, [true, false, false, false], false),
            // tabled hearts + tabled queen
            OutcomeContext::new([2, 1, 0, 0], None, 3, true, [true, true, false, false], false),
            // captured queen, 13 raw points on another seat already
            OutcomeContext::new([13, 0, 0, 0], Some(2), 0, false, [true, false, false, false], false),
            // R=0, all hearts captured
            OutcomeContext::new([5, 4, 3, 1], Some(1), 0, false, [true, false, false, false], false),
            // moon-shaped b (13 hearts with queen captor) -> deterministic moon
            OutcomeContext::new([0, 0, 0, 13], Some(3), 0, false, [true, false, false, false], false),
            // final trick, all four candidates, queen bundled
            OutcomeContext::new([4, 4, 3, 1], None, 1, true, [true, true, true, true], true),
            // final trick, queen already captured, hearts bundled
            OutcomeContext::new([4, 4, 3, 1], Some(0), 1, false, [true, true, false, false], true),
            // completed hearts only on one seat (moon still eligible)
            OutcomeContext::new([6, 0, 0, 0], None, 0, false, [true, false, false, false], false),
        ];
        for ctx in &contexts {
            for _ in 0..20 {
                let class: [f32; 5] = [rng.f32(), rng.f32(), rng.f32(), rng.f32(), rng.f32()];
                let mut comp = [0f32; 144];
                for v in comp.iter_mut() {
                    *v = rng.f32() * 3.0;
                }
                let d = outcome_distribution(&class, &comp, ctx);
                let mass = d.total_mass();
                assert!((mass - 1.0).abs() <= 2e-5, "mass {mass} ctx {ctx:?}");
                assert!(d.normal_prob >= 0.0 && d.moon_prob.iter().all(|&x| x >= 0.0));
                let alpha_sum: f32 = d.alpha.iter().sum();
                if d.normal_prob > 0.0 {
                    assert!((alpha_sum - 1.0).abs() <= 2e-5, "alpha sum {alpha_sum}");
                }
            }
        }
    }

    #[test]
    fn moon_eligibility_cases() {
        // hearts split across two seats -> no moon
        let ctx = OutcomeContext::new([3, 2, 0, 0], None, 0, false, [true, false, false, false], false);
        assert_eq!(ctx.moon_eligible(), [false; 4]);
        // all completed hearts on seat 1, queen free -> only moon_1
        let ctx = OutcomeContext::new([0, 5, 0, 0], None, 0, false, [true, false, false, false], false);
        assert_eq!(ctx.moon_eligible(), [false, true, false, false]);
        // tabled hearts bundled to w=2 and completed hearts on seat 2 -> moon_2 via w=2
        let ctx = OutcomeContext::new([0, 0, 4, 0], None, 2, false, [false, false, true, false], false);
        assert!(ctx.moon_eligible()[2]);
        // queen captured by 0 kills moon_1
        let ctx = OutcomeContext::new([0, 5, 0, 0], Some(0), 0, false, [true, false, false, false], false);
        assert!(!ctx.moon_eligible()[1]);
    }

    fn brute_allocations(r: u8) -> Vec<[u8; 4]> {
        let mut out = Vec::new();
        for a in 0..=r {
            for b in 0..=(r - a) {
                for c in 0..=(r - a - b) {
                    out.push([a, b, c, r - a - b - c]);
                }
            }
        }
        out
    }

    #[test]
    fn cache_matches_brute_force_enumeration() {
        let cache = test_cache();
        assert_eq!(cache.tuple_count(), 2380);
        let p = heart_distributions();
        let mut rng = Rng(777);
        // test many (b,q,k), incl. R=0 and sum=13
        let mut cases: Vec<([u8; 4], usize, usize)> = Vec::new();
        for _ in 0..60 {
            let b = cache.tuples[rng.below(2380)];
            cases.push((b, rng.below(4), rng.below(9)));
        }
        cases.push(([13, 0, 0, 0], 0, 0)); // moon-shaped terminal
        cases.push(([13, 0, 0, 0], 1, 3)); // 13 on another seat than queen captor
        cases.push(([4, 3, 3, 3], 2, 8)); // sum 13
        cases.push(([0, 0, 0, 0], 3, 5)); // R=13
        for (b, q, k) in cases {
            let r = 13 - b.iter().sum::<u8>();
            // brute M and G (absolute seats; cache stores absolute)
            let mut m_brute = 0f32;
            let mut g_brute = [0f32; 4];
            let mut mass = 0f32;
            for d in brute_allocations(r) {
                let pmf = multinomial_log_pmf([d[0] as i32, d[1] as i32, d[2] as i32, d[3] as i32], r, p[k]).exp();
                mass += pmf;
                let mut raw = b;
                for s in 0..4 {
                    raw[s] += d[s];
                }
                raw[q] += 13;
                let moon = (0..4).any(|s| raw[s] == 26 && (0..4).all(|j| j == s || raw[j] == 0));
                if !moon {
                    m_brute += pmf;
                    let u = utility_u01(cache.start_scores, raw, cache.target_score, cache.rules_id);
                    for j in 0..4 {
                        g_brute[j] += pmf * u[j];
                    }
                }
            }
            assert!((mass - 1.0).abs() <= 2e-5, "multinomial mass {mass}");
            let (m, g) = cache.component_abs(b, q, k);
            assert!((m - m_brute).abs() <= 2e-5, "M {m} vs brute {m_brute} b={b:?} q={q} k={k}");
            for j in 0..4 {
                assert!((g[j] - g_brute[j]).abs() <= 2e-5, "G[{j}] {} vs brute {} b={b:?} q={q} k={k}", g[j], g_brute[j]);
            }
        }
    }

    #[test]
    fn cache_composition_matches_direct_enumeration() {
        let cache = test_cache();
        let mut rng = Rng(4242);
        let ctx = OutcomeContext::new([3, 1, 0, 2], None, 2, true, [true, true, false, true], false);
        let class: [f32; 5] = [rng.f32(), rng.f32(), rng.f32(), rng.f32(), rng.f32()];
        let mut comp = [0f32; 144];
        for v in comp.iter_mut() {
            *v = rng.f32() * 2.0;
        }
        // direct enumeration over all raw outcomes under the predicted mixture
        let dist = outcome_distribution(&class, &comp, &ctx);
        assert!((dist.total_mass() - 1.0).abs() <= 2e-5);
        let p = heart_distributions();
        let r = ctx.residual_r();
        let mut direct = [0f32; 4];
        // normal part: sum over components of alpha * sum_d pmf/M * U01(raw)
        for w in 0..4 {
            if !ctx.candidate_w[w] {
                continue;
            }
            let b = ctx.bundled_b(w);
            for q in 0..4 {
                if !ctx.allowed_q(w, q) {
                    continue;
                }
                for k in 0..9 {
                    let a = dist.alpha[component_index(w, q, k)];
                    if a == 0.0 {
                        continue;
                    }
                    let mm = nonmoon_prob(b, q, r, p[k]);
                    for d in brute_allocations(r) {
                        let pmf = multinomial_log_pmf([d[0] as i32, d[1] as i32, d[2] as i32, d[3] as i32], r, p[k]).exp();
                        let mut raw = b;
                        for s in 0..4 {
                            raw[s] += d[s];
                        }
                        raw[q] += 13;
                        let moon = (0..4).any(|s| raw[s] == 26 && (0..4).all(|j| j == s || raw[j] == 0));
                        if moon {
                            continue; // conditioned out by M
                        }
                        // cache is in absolute seats with my_seat=0 -> relative == absolute
                        let u = utility_u01(cache.start_scores, raw, cache.target_score, cache.rules_id);
                        for j in 0..4 {
                            direct[j] += dist.normal_prob * a * (pmf / mm) * u[j];
                        }
                    }
                }
            }
        }
        for s in 0..4 {
            if dist.moon_prob[s] > 0.0 {
                let u = cache.moon_u01[s];
                for j in 0..4 {
                    direct[j] += dist.moon_prob[s] * u[j];
                }
            }
        }
        let v = compose_value(&class, &comp, &ctx, cache, 0);
        for j in 0..4 {
            assert!((v[j] - direct[j]).abs() <= 2e-5, "V[{j}] {} vs direct {}", v[j], direct[j]);
        }
    }

    #[test]
    fn cache_rotation_consistency() {
        let scores = [10i16, 20, 30, 40];
        let cache = UtilityExpectationCache::new(scores, 75, RULES_PLAYOK75);
        // rotate scores by my_seat and query in relative coordinates
        let my = 2usize;
        let mut rel_scores = [0i16; 4];
        for r in 0..4 {
            rel_scores[r] = scores[(my + r) & 3];
        }
        // a cache built on rel_scores with my_seat=0 must agree after rotation
        let cache_rel = UtilityExpectationCache::new(rel_scores, 75, RULES_PLAYOK75);
        let b_rel = [2u8, 1, 0, 3];
        let (m1, g1) = cache.component_relative(b_rel, 1, 6, my);
        let (m2, g2) = cache_rel.component_relative(b_rel, 1, 6, 0);
        assert!((m1 - m2).abs() <= 1e-6);
        for j in 0..4 {
            assert!((g1[j] - g2[j]).abs() <= 1e-6, "rotated G[{j}] {} vs {}", g1[j], g2[j]);
        }
        // uniform component is rotation invariant in k; heavy/light rotate
        assert_eq!(rotate_component_index(0, 3), 0);
        assert_eq!(rotate_component_index(1, 1), 2); // heavy rel0 -> abs seat1 -> heavy_1
        assert_eq!(rotate_component_index(5, 3), 5 + 3);
        // moon utilities rotate
        let moons = cache.moon_utilities_relative(my);
        for r in 0..4 {
            assert_eq!(moons[r], cache_rel.moon_u01[r]);
        }
    }

    #[test]
    fn negative_scores_near_termination_cache() {
        let cache = UtilityExpectationCache::new([-26, 58, 62, 70], 75, RULES_PLAYOK75);
        for b in [[0u8, 0, 0, 0], [5, 4, 3, 1], [13, 0, 0, 0]] {
            for q in 0..4 {
                let (m, g) = cache.component_abs(b, q, 0);
                assert!(m >= 0.0 && m <= 1.0 + 1e-6);
                assert!(g.iter().all(|&x| x >= -1e-6 && x <= 1.0 + 1e-6));
            }
        }
    }

    #[test]
    fn pass_triples_286_unique_sorted() {
        let triples = pass_triples();
        assert_eq!(triples.len(), 286);
        assert_eq!(triples[0], [0, 1, 2]);
        assert_eq!(triples[285], [10, 11, 12]);
        let mut seen = std::collections::HashSet::new();
        for t in triples {
            assert!(t[0] < t[1] && t[1] < t[2] && t[2] < 13);
            assert!(seen.insert(t), "duplicate triple {t:?}");
            // popcount of the 13-bit mask is exactly 3
            let mask: u32 = (1 << t[0]) | (1 << t[1]) | (1 << t[2]);
            assert_eq!(mask.count_ones(), 3);
        }
        // lexicographic order
        for w in triples.windows(2) {
            assert!(w[0] < w[1]);
        }
        // index parity spot checks: (0,1,k) occupies 0..10, (0,2,k) starts at 11
        assert_eq!(triples[1], [0, 1, 3]);
        assert_eq!(triples[10], [0, 1, 12]);
        assert_eq!(triples[11], [0, 2, 3]);
    }

    #[test]
    fn pass_interaction_features_spot() {
        // hand: all spades low + QS etc. Use ascending hand 0..13 minus 12 plus 36 etc.
        let hand: [u8; 13] = [0, 1, 2, 13, 14, 26, 27, 28, 36, 37, 39, 40, 41];
        // pass the three spades below Q (positions 5,6,7)
        let f = interaction_features(&hand, [5, 6, 7]);
        assert_eq!(f[15], 1.0, "all same suit");
        assert_eq!(f[8], 1.0, "QS in K, no spades below Q in K");
        // pass QS + KS + AS (positions 8,9 and need AS: not present) -> use different hand
        let hand2: [u8; 13] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 36, 37, 38, 39];
        let f2 = interaction_features(&hand2, [9, 10, 11]); // QS,KS,AS
        assert_eq!(f2[10], 1.0);
        assert_eq!(f2[12], 1.0);
        assert_eq!(f2[8], 0.0);
        // pass two hearts
        let hand3: [u8; 13] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 49, 50, 51];
        let f3 = interaction_features(&hand3, [10, 11, 12]); // QH,KH,AH
        assert_eq!(f3[13], 1.0);
        assert_eq!(f3[14], 1.0);
        assert_eq!(f3[15], 1.0);
    }

    #[test]
    fn pass_pair_gather_matches_full_matmul() {
        let net = random_pass_net(99);
        let mut rng = Rng(5);
        let z: Vec<f32> = (0..128).map(|_| rng.f32() * 0.5).collect();
        let hand: [u8; 13] = [0, 4, 8, 13, 17, 22, 26, 30, 33, 36, 39, 45, 51];
        for dir in 0..3 {
            let gathered = net.pair_scores_gathered(&z, &hand, dir);
            let full = net.pair_scores_full(&z);
            let mut n = 0usize;
            for i in 0..13 {
                for j in (i + 1)..13 {
                    let row = pair_row(dir, hand[i] as usize, hand[j] as usize);
                    assert!(
                        (gathered[n] - full[row]).abs() <= 1e-6,
                        "dir {dir} pair {n}: gathered {} vs full {}",
                        gathered[n],
                        full[row]
                    );
                    n += 1;
                }
            }
        }
    }

    #[test]
    fn pass_score_all_best_and_shapes() {
        let net = random_pass_net(7);
        let mut bits = 0u64;
        for c in [0u8, 5, 9, 13, 20, 26, 30, 33, 36, 39, 44, 48, 51] {
            bits |= 1u64 << c;
        }
        let obs = encode_prepass(CardSet(bits), 0, PassDirection::Left, [0, 0, 0, 0], 75);
        let s = net.score_all(&obs);
        assert_eq!(s.scores.len(), 286);
        assert!(s.scores.iter().all(|x| x.is_finite()));
        // best is argmax with lowest-index tie break
        let mut best = 0usize;
        for i in 1..286 {
            if s.scores[i] > s.scores[best] {
                best = i;
            }
        }
        assert_eq!(s.best_index, best);
        assert_eq!(s.best_triple, pass_triples()[best]);
    }

    #[test]
    fn play_policy_masking_and_paths() {
        let net = random_play_net(11);
        let v = test_view();
        let obs = encode_view_play(&v);
        let out = net.policy_only(&obs);
        let mask = obs.legal_mask();
        let psum: f32 = out.probs.iter().sum();
        assert!((psum - 1.0).abs() <= 1e-5, "policy mass {psum}");
        for c in 0..52 {
            if mask & (1u64 << c) == 0 {
                assert_eq!(out.probs[c], 0.0, "illegal card {c} must be masked");
            }
        }
        assert!(out.best_card.is_some());
        // policy_value policy part agrees with policy_only
        let cache = test_cache();
        let full = net.policy_value(&obs, cache, 0);
        for c in 0..52 {
            assert!((full.policy_probs[c] - out.probs[c]).abs() <= 1e-6);
        }
        assert!(full.value_rel.iter().all(|&x| x.is_finite()));
        assert!(full.value_rel.iter().all(|&x| x >= -1e-6 && x <= 1.0 + 1e-6));
        // logits shapes
        let (pl, vl) = net.play_logits(&obs);
        assert_eq!(pl.len(), 52);
        assert_eq!(vl.len(), 149);
    }

    #[test]
    fn deterministic_all_penalties_awarded_compose() {
        let cache = test_cache();
        // all hearts captured, queen captured by seat 1: raw = [5,4+13,3,1]
        let ctx = OutcomeContext::new([5, 4, 3, 1], Some(1), 0, false, [true, false, false, false], false);
        let class = [0.3, -1.0, 0.2, 0.0, 1.0];
        let comp = [0.7f32; 144];
        let d = outcome_distribution(&class, &comp, &ctx);
        assert!((d.total_mass() - 1.0).abs() <= 2e-5);
        assert_eq!(d.normal_prob, 1.0);
        let v = compose_value(&class, &comp, &ctx, cache, 0);
        let expect = utility_u01(cache.start_scores, [5, 17, 3, 1], cache.target_score, RULES_PLAYOK75);
        for j in 0..4 {
            assert!((v[j] - expect[j]).abs() <= 2e-5, "V[{j}] {} vs {}", v[j], expect[j]);
        }
    }

    /// Python-vs-Rust `.ihbn` parity (§6): run with the fixture generated by
    /// `ml/train_nnue.py --smoke-test`. Env: NNUE_PLAY_IHBN, NNUE_PASS_IHBN,
    /// NNUE_PARITY_FIXTURE. Max abs diff must be <= 2e-4 on both models.
    #[test]
    #[ignore]
    fn python_rust_ihbn_parity() {
        let play_path = std::env::var("NNUE_PLAY_IHBN").expect("set NNUE_PLAY_IHBN");
        let pass_path = std::env::var("NNUE_PASS_IHBN").expect("set NNUE_PASS_IHBN");
        let fix_path = std::env::var("NNUE_PARITY_FIXTURE").expect("set NNUE_PARITY_FIXTURE");
        let play = PlayNet::load(&std::fs::read(&play_path).unwrap()).unwrap();
        let pass = PassRankerNet::load(&std::fs::read(&pass_path).unwrap()).unwrap();
        let text = std::fs::read_to_string(&fix_path).unwrap();
        let fix: serde_json::Value = serde_json::from_str(&text).unwrap();
        let to_obs = |o: &serde_json::Value| -> CanonicalObs {
            let mut obs = CanonicalObs::default();
            for c in 0..52 {
                for k in 0..7 {
                    obs.cards[c][k] = o["cards"][c][k].as_u64().unwrap() as u8;
                }
            }
            for g in 0..54 {
                obs.globals[g] = o["globals"][g].as_u64().unwrap() as u8;
            }
            obs
        };
        let play_obs = to_obs(&fix["play_obs"]);
        let (pl, vl) = play.play_logits(&play_obs);
        let exp_pl: Vec<f64> = fix["play_policy_logits"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
        let exp_vl: Vec<f64> = fix["play_value_logits"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
        let mut maxd = 0f64;
        for i in 0..52 {
            maxd = maxd.max((pl[i] as f64 - exp_pl[i]).abs());
        }
        for i in 0..149 {
            maxd = maxd.max((vl[i] as f64 - exp_vl[i]).abs());
        }
        assert!(maxd <= 2e-4, "play parity max abs diff {maxd} > 2e-4");
        let pass_obs = to_obs(&fix["pass_obs"]);
        let s = pass.score_all(&pass_obs);
        let exp: Vec<f64> = fix["pass_scores"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
        let mut maxd = 0f64;
        for i in 0..286 {
            maxd = maxd.max((s.scores[i] as f64 - exp[i]).abs());
        }
        assert!(maxd <= 2e-4, "pass parity max abs diff {maxd} > 2e-4");
        eprintln!("parity ok: play+pass max abs diff <= 2e-4");
    }

    /// Release latency microbenchmark (§6): run with
    /// `cargo test --release latency_benchmark -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn latency_benchmark() {
        use std::time::Instant;
        let play = random_play_net(2024);
        let pass = random_pass_net(2025);
        let v = test_view();
        let obs = encode_view_play(&v);
        let cache = test_cache();
        // warm-up
        for _ in 0..200 {
            let _ = play.policy_value(&obs, cache, 0);
        }
        let n = 10_000;
        let mut times = Vec::with_capacity(n);
        for _ in 0..n {
            let t = Instant::now();
            let _ = play.policy_value(&obs, cache, 0);
            times.push(t.elapsed().as_nanos() as f64);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let pct = |p: f64| times[((p * (n as f64 - 1.0)) as usize).min(n - 1)];
        eprintln!(
            "play encode+policy+value ns: p50={:.0} p95={:.0} p99={:.0} (target p95 < 60000)",
            pct(0.50),
            pct(0.95),
            pct(0.99)
        );
        // cold cache build
        let t = Instant::now();
        let c = UtilityExpectationCache::new([70, -10, 85, 74], 75, RULES_PLAYOK75);
        eprintln!("cold utility cache build: {:.1} ms ({} states)", t.elapsed().as_secs_f64() * 1000.0, c.tuple_count());
        // pass all-286
        let mut bits = 0u64;
        for cc in [0u8, 5, 9, 13, 20, 26, 30, 33, 36, 39, 44, 48, 51] {
            bits |= 1u64 << cc;
        }
        let pobs = encode_prepass(CardSet(bits), 0, PassDirection::Left, [0, 0, 0, 0], 75);
        for _ in 0..100 {
            let _ = pass.score_all(&pobs);
        }
        let mut times = Vec::with_capacity(n);
        for _ in 0..n {
            let t = Instant::now();
            let _ = pass.score_all(&pobs);
            times.push(t.elapsed().as_nanos() as f64);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let pct = |p: f64| times[((p * (n as f64 - 1.0)) as usize).min(n - 1)];
        eprintln!(
            "pass all-286 ns: p50={:.0} p95={:.0} p99={:.0} (target p95 < 500000)",
            pct(0.50),
            pct(0.95),
            pct(0.99)
        );
    }
}
