//! Exact-DP constrained neural belief sampler (V5 spec §1.2).
//!
//! `PreparedBelief::prepare` validates a `PlayerView` exactly as §1.2
//! (disjoint hands/history, unique plays, public turn order, known pass cards
//! played by their recipients, remaining sizes, replayed void / trick-zero /
//! hand-point evidence), locks still-unplayed known outbound cards and a
//! publicly known `2♣` leader, then builds the `F[N+1][c0+1][c1+1]` forward
//! log-sum-exp DP (`log_z`) over unary log-potentials. Backward ancestral
//! sampling draws iid worlds with `weight = 1.0` and zero rejection.
//! `PreparedBelief::from_parts` exposes the same DP for small-pool tests.

use rand::Rng;

use crate::core::PlayerView;
use crate::core::card::{Card, CardSet, FULL_DECK_BITS, PassDirection, Suit, TWO_CLUBS_INDEX};
use crate::core::rules::resolve_trick;
use crate::ml::ihbn::IhbnModel;
use crate::search::sampler::SampledWorld;

/// Neural belief network: a canonical `.ihbn` belief model
/// (`crate::ml::ihbn::IhbnModel`, kind = belief). Load with
/// `IhbnModel::from_ihbn_bytes` / `IhbnModel::load`.
pub type NeuralBeliefNet = IhbnModel;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InconsistentObservation(pub String);
impl std::fmt::Display for InconsistentObservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "inconsistent observation: {}", self.0)
    }
}
impl std::error::Error for InconsistentObservation {}

fn ierr<T>(msg: impl Into<String>) -> Result<T, InconsistentObservation> {
    Err(InconsistentObservation(msg.into()))
}

#[inline]
fn lse3(v: [f32; 3]) -> f32 {
    let m = v[0].max(v[1]).max(v[2]);
    if m == f32::NEG_INFINITY {
        return f32::NEG_INFINITY;
    }
    let s: f32 = v.iter().map(|x| (x - m).exp()).sum();
    m + s.ln()
}

/// Exact DP log-partition function for a small/large pool.
/// `logits[t][j]` is the log-potential of assigning free card `t` to opponent
/// `j` (ignored where `allowed` is false). `caps = [c0,c1,c2]` with
/// `c0+c1+c2 == logits.len()`. Returns `-inf` iff no feasible assignment exists.
pub fn dp_log_z(logits: &[[f32; 3]], allowed: &[[bool; 3]], caps: [usize; 3]) -> f32 {
    let n = logits.len();
    if n > 52
        || allowed.len() != n
        || caps.iter().any(|&c| c > n)
        || caps.iter().sum::<usize>() != n
    {
        return f32::NEG_INFINITY;
    }
    let (c0, c1, c2) = (caps[0], caps[1], caps[2]);
    let sb = c1 + 1;
    let sa = (c0 + 1) * sb;
    let idx = |t: usize, a: usize, b: usize| t * sa + a * sb + b;
    let mut f = vec![f32::NEG_INFINITY; (n + 1) * sa];
    f[idx(0, 0, 0)] = 0.0;
    for t in 1..=n {
        for a in 0..=c0.min(t) {
            for b in 0..=c1.min(t - a) {
                let k = t - a - b;
                if k > c2 {
                    continue;
                }
                let mut v = [f32::NEG_INFINITY; 3];
                if a > 0 && allowed[t - 1][0] {
                    let p = f[idx(t - 1, a - 1, b)];
                    if p.is_finite() {
                        v[0] = p + logits[t - 1][0];
                    }
                }
                if b > 0 && allowed[t - 1][1] {
                    let p = f[idx(t - 1, a, b - 1)];
                    if p.is_finite() {
                        v[1] = p + logits[t - 1][1];
                    }
                }
                if k >= 1 && allowed[t - 1][2] {
                    let p = f[idx(t - 1, a, b)];
                    if p.is_finite() {
                        v[2] = p + logits[t - 1][2];
                    }
                }
                f[idx(t, a, b)] = lse3(v);
            }
        }
    }
    f[idx(n, c0, c1)]
}

/// Caller-owned scratch for backward sampling (reused across draws / WASM).
#[derive(Clone, Debug, Default)]
pub struct SampleScratch {
    pub pred: [f32; 4],
    pub counts: [usize; 3],
}

#[derive(Clone, Debug)]
pub struct PreparedBelief {
    pub my_seat: u8,
    pub base_hands: [CardSet; 4],
    pub free_cards: Vec<u8>,
    pub capacities_rel: [usize; 3],
    pub allowed_masks: Vec<u8>,
    pub logits: Vec<[f32; 3]>,
    pub dp: Vec<f32>,
    pub dp_c0: usize,
    pub dp_c1: usize,
    pub dp_c2: usize,
    pub dead_cap: usize,
    pub log_z: f32,
    pub opp_seats: [u8; 3],
}

impl PreparedBelief {
    /// Full §1.2 validation + DP preparation from a player view and the belief
    /// net's `[52][3]` log-potentials (row = card, col = relative opponent).
    pub fn prepare(
        view: &PlayerView,
        logits: &[[f32; 3]; 52],
    ) -> Result<Self, InconsistentObservation> {
        Self::prepare_impl(view, || Ok(*logits), None)
    }
    /// Prepare directly from a belief `.ihbn` model: encode the view, run the
    /// belief forward pass, and prepare the DP from its log-potentials.
    pub fn prepare_with_model(
        view: &PlayerView,
        model: &IhbnModel,
        rules: impl Into<crate::ml::obs::ModelRules>,
    ) -> Result<Self, InconsistentObservation> {
        Self::prepare_impl(view, || {
            let rules = rules.into();
            let hold = view.pass_dir == crate::core::PassDirection::Hold;
            let obs = crate::ml::obs::CanonicalObs::from_player_view(
                view,
                rules,
                hold || view.passed_out.len() == 3,
                hold || view.received.len() == 3,
            );
            let mut idx_buf = [0usize; crate::ml::obs::MAX_PLAY_SPARSE_INDICES];
            let idx_len = crate::ml::obs::sparse_indices_play_buf(&obs, &mut idx_buf);
            let mut logits_arr = [0.0f32; 156];
            model
                .belief_logits_into(&idx_buf[..idx_len], &mut logits_arr)
                .map_err(|e| InconsistentObservation(e.0))?;
            Ok(std::array::from_fn(|card| std::array::from_fn(|j| logits_arr[card * 3 + j])))
        }, None)
    }
    /// Like [`Self::prepare`] but reuses a caller-owned scratch buffer for the
    /// DP workspace (its allocation is retained by the caller afterwards only
    /// as capacity; the prepared DP table itself is owned by the result so
    /// any number of worlds can be drawn from it).
    pub fn prepare_with_scratch(
        view: &PlayerView,
        logits: &[[f32; 3]; 52],
        scratch: &mut Vec<f32>,
    ) -> Result<Self, InconsistentObservation> {
        Self::prepare_impl(view, || Ok(*logits), Some(scratch))
    }
    fn prepare_impl(
        view: &PlayerView,
        infer: impl FnOnce() -> Result<[[f32; 3]; 52], InconsistentObservation>,
        mut scratch: Option<&mut Vec<f32>>,
    ) -> Result<Self, InconsistentObservation> {
        let my = view.seat;
        if my > 3 || view.trick_leader > 3 || view.passed_to.is_some_and(|s| s >= 4 || s == my) {
            return ierr("seat out of range");
        }
        if [view.hand, view.played, view.received, view.passed_out]
            .iter()
            .any(|h| h.0 & !FULL_DECK_BITS != 0)
        {
            return ierr("card set contains an out-of-range card");
        }
        if !view
            .received
            .difference(view.hand.union(view.played_by[my]))
            .is_empty()
        {
            return ierr("received card is absent from own hand and plays");
        }
        // Disjoint hand/played.
        if view.hand.0 & view.played.0 != 0 {
            return ierr("my hand overlaps played cards");
        }
        // played_by disjoint and union == played.
        let mut union = 0u64;
        for s in 0..4 {
            if union & view.played_by[s].0 != 0 {
                return ierr("played_by sets overlap");
            }
            union |= view.played_by[s].0;
        }
        if union != view.played.0 {
            return ierr("played_by union != played");
        }
        if view.history_len > 13 {
            return ierr("history_len > 13");
        }
        if view.trick_len > 3 {
            return ierr("trick_len > 3");
        }
        if view.trick_idx < view.history_len {
            return ierr(format!(
                "trick_idx {} < history_len {}",
                view.trick_idx, view.history_len
            ));
        }
        let missing_tricks = view.trick_idx - view.history_len;
        if view.trick_idx >= 13 {
            return ierr("belief requires a remaining decision");
        }
        // Sequential public plays: history then current trick.
        struct Play {
            card: u8,
            actor: usize,
        }
        let mut plays: Vec<Play> = Vec::with_capacity(52);
        let mut prev_winner: Option<usize> = None;
        for t in 0..view.history_len as usize {
            let tr = &view.history[t];
            let leader = tr.leader as usize;
            if leader > 3 || tr.winner > 3 {
                return ierr("history seat out of range");
            }
            if t > 0 {
                if Some(leader) != prev_winner {
                    return ierr("history leader != previous winner (turn order)");
                }
            }
            if tr.cards.iter().any(|c| c.0 >= 52) {
                return ierr("history card out of range");
            }
            let (w, pts) = resolve_trick(leader, tr.cards);
            if w as u8 != tr.winner {
                return ierr(format!("history trick {t} winner mismatch"));
            }
            if pts != tr.points {
                return ierr(format!("history trick {t} points mismatch"));
            }
            for pos in 0..4 {
                plays.push(Play {
                    card: tr.cards[pos].0,
                    actor: (leader + pos) & 3,
                });
            }
            prev_winner = Some(w);
        }
        // Current partial trick leader must match previous winner if any.
        if view.history_len > 0 {
            if Some(view.trick_leader) != prev_winner {
                return ierr("current trick leader != previous winner");
            }
        }
        for pos in 0..view.trick_len as usize {
            plays.push(Play {
                card: view.trick_cards[pos].0,
                actor: (view.trick_leader + pos) & 3,
            });
        }
        if missing_tricks == 0 {
            if plays.first().is_some_and(|p| p.card != TWO_CLUBS_INDEX) {
                return ierr("opening play must be 2C");
            }
            if plays.is_empty()
                && (view.hand.contains(Card::TWO_CLUBS) != (view.trick_leader == my))
            {
                return ierr("opening hand and leader disagree about 2C");
            }
        }
        // Public play set equals sequential plays, actors match played_by.
        let mut seq_bits = 0u64;
        for p in &plays {
            if p.card >= 52 {
                return ierr("public card out of range");
            }
            if seq_bits & (1u64 << p.card) != 0 {
                return ierr("duplicate public play");
            }
            seq_bits |= 1u64 << p.card;
            if !view.played_by[p.actor].contains(Card(p.card)) {
                return ierr("played_by does not contain sequential play");
            }
        }
        if seq_bits != view.played.0 {
            return ierr("played set != sequential public plays");
        }
        // Replay voids / penalty-only / hearts / hand points and compare.
        let mut voids_recon = [0u8; 4];
        let mut penalty_recon = [false; 4];
        let mut hearts = false;
        let mut points_recon = [0u8; 4];
        // Re-derive trick boundaries from the sequential play list.
        {
            let mut cur: [Card; 4] = [Card::TWO_CLUBS; 4];
            let mut leader = 0usize;
            for (i, p) in plays.iter().enumerate() {
                let pos = i % 4;
                let trick_idx = (i / 4) as u8 + missing_tricks;
                if pos == 0 {
                    leader = p.actor;
                }
                let card = Card(p.card);
                if pos > 0 {
                    let lead_suit = cur[0].suit_idx() as u8;
                    if card.suit_idx() as u8 != lead_suit {
                        voids_recon[p.actor] |= 1u8 << lead_suit;
                        if trick_idx == 0 && card.is_penalty() {
                            penalty_recon[p.actor] = true;
                        }
                    }
                } else if missing_tricks == 0
                    && trick_idx >= 1
                    && !hearts
                    && card.suit_idx() == Suit::Hearts as usize
                {
                    crate::core::rules::record_unbroken_heart_lead(
                        &mut voids_recon[p.actor],
                        &mut penalty_recon[p.actor],
                        view.qs_breaks_hearts,
                    );
                }
                if crate::core::rules::breaks_hearts(card, view.qs_breaks_hearts) {
                    hearts = true;
                }
                cur[pos] = card;
                if pos == 3 {
                    let (w, pts) = resolve_trick(leader, cur);
                    points_recon[w] += pts;
                }
            }
        }
        if missing_tricks == 0 {
            if voids_recon != view.void_mask {
                return ierr(format!(
                    "void_mask mismatch: supplied {:?} replayed {voids_recon:?}",
                    view.void_mask
                ));
            }
            if penalty_recon != view.only_penalty_trick0 {
                return ierr("only_penalty_trick0 mismatch with replay");
            }
            if hearts != view.hearts_broken {
                return ierr("hearts_broken mismatch with replay");
            }
            if points_recon != view.hand_points {
                return ierr(format!(
                    "hand_points mismatch: supplied {:?} replayed {points_recon:?}",
                    view.hand_points
                ));
            }
        } else {
            for s in 0..4 {
                if (view.void_mask[s] & voids_recon[s]) != voids_recon[s] {
                    return ierr(format!(
                        "void_mask[{s}] missing replayed voids: supplied {:?} replayed {voids_recon:?}",
                        view.void_mask
                    ));
                }
                if penalty_recon[s] && !view.only_penalty_trick0[s] {
                    return ierr("only_penalty_trick0 missing replayed flag");
                }
                if view.hand_points[s] < points_recon[s] {
                    return ierr(format!(
                        "hand_points[{s}]={} < replayed {}",
                        view.hand_points[s], points_recon[s]
                    ));
                }
            }
            if hearts && !view.hearts_broken {
                return ierr("hearts_broken false despite replayed heart break");
            }
        }
        // Remaining sizes: exactly 13 - plays - missing_tricks by each seat.
        let mut play_counts = [0u8; 4];
        for p in &plays {
            play_counts[p.actor] += 1;
        }
        for s in 0..4 {
            let expect = 13u8.saturating_sub(play_counts[s].saturating_add(missing_tricks));
            if view.hand_sizes[s] != expect {
                return ierr(format!(
                    "hand_sizes[{s}]={} != 13-plays-missing ({expect})",
                    view.hand_sizes[s]
                ));
            }
        }
        if view.hand.len() as u8 != view.hand_sizes[my] {
            return ierr("my hand size != hand_sizes[my]");
        }
        // Known pass cards played by their recipients.
        if let Some(to) = view.passed_to {
            for c in view.passed_out.iter() {
                if view.played.contains(c) && !view.played_by[to].contains(c) {
                    return ierr("known outgoing card not played by recipient");
                }
            }
        } else if !view.passed_out.is_empty() {
            return ierr("outgoing cards but no recipient");
        }
        if let Some(_from) = view.received_from {
            for c in view.received.iter() {
                if view.played.contains(c) && !view.played_by[my].contains(c) {
                    return ierr("known incoming card not played by me");
                }
            }
        }
        if view.pass_dir == PassDirection::Hold
            && (!view.passed_out.is_empty() || !view.received.is_empty())
        {
            return ierr("hold hand with pass cards");
        }
        // Card locking.
        let opps: [usize; 3] = [(my + 1) & 3, (my + 2) & 3, (my + 3) & 3];
        let mut base = [CardSet::EMPTY; 4];
        base[my] = view.hand;
        let mut locks: Vec<(u8, usize)> = Vec::new(); // (card, abs seat)
        if missing_tricks == 0 {
            if let Some(to) = view.passed_to {
                for c in view.passed_out.iter() {
                    if !view.played.contains(c) {
                        locks.push((c.0, to));
                    }
                }
            }
            // Publicly known 2C leader.
            let opening_leader: Option<usize> = if view.history_len > 0 {
                Some(view.history[0].leader as usize)
            } else if view.trick_idx == 0 {
                Some(view.trick_leader)
            } else {
                None
            };
            let two_clubs = Card(TWO_CLUBS_INDEX);
            if let Some(leader) = opening_leader {
                if !view.played.contains(two_clubs) && !view.hand.contains(two_clubs) {
                    if leader == my {
                        return ierr("opening leader is me but 2C is unseen (I do not hold it)");
                    }
                    locks.push((TWO_CLUBS_INDEX, leader));
                }
            }
        }
        // Coalesce / conflict-check locks, check hard restrictions BEFORE pooling.
        let mut locked_card_seat: [Option<usize>; 52] = [None; 52];
        for &(card_idx, seat) in &locks {
            if seat == my {
                return ierr("card locked to me but not in my hand");
            }
            if view.hand.contains(Card(card_idx)) || view.played.contains(Card(card_idx)) {
                return ierr("locked card is not unseen");
            }
            if let Some(prev) = locked_card_seat[card_idx as usize] {
                if prev != seat {
                    return ierr("conflicting locks for one card");
                }
                continue;
            }
            locked_card_seat[card_idx as usize] = Some(seat);
            let c = Card(card_idx);
            if (view.void_mask[seat] & (1u8 << (c.suit_idx() as u8))) != 0 {
                return ierr("locked card forbidden by void");
            }
            if view.only_penalty_trick0[seat] && !c.is_penalty() {
                return ierr("locked card forbidden by trick-zero penalty-only");
            }
            base[seat].insert(c);
        }
        // Residual capacities.
        let mut caps = [0usize; 3];
        for (j, &opp) in opps.iter().enumerate() {
            let locked_n = base[opp].len();
            if locked_n as u8 > view.hand_sizes[opp] {
                return ierr("negative residual capacity");
            }
            caps[j] = (view.hand_sizes[opp] - locked_n as u8) as usize;
        }
        let unseen = CardSet(FULL_DECK_BITS & !view.hand.0 & !view.played.0);
        let mut locked_bits = 0u64;
        for &opp in &opps {
            locked_bits |= base[opp].0;
        }
        let pool = CardSet(unseen.0 & !locked_bits);
        let mut free_cards: Vec<u8> = pool.iter().map(|c| c.0).collect();
        if let Some(qs_pos) = free_cards.iter().position(|&c| c == 36) {
            let last = free_cards.len() - 1;
            free_cards.swap(qs_pos, last);
        }
        let cap_sum: usize = caps.iter().sum();
        if missing_tricks == 0 {
            if free_cards.len() != cap_sum {
                return ierr(format!(
                    "free pool {} != sum capacities {:?}",
                    free_cards.len(),
                    caps
                ));
            }
        } else if free_cards.len() < cap_sum {
            return ierr(format!(
                "free pool {} < sum capacities {:?}",
                free_cards.len(),
                caps
            ));
        }
        let dead_cap = free_cards.len() - cap_sum;
        // Allowed + logits.
        // Encoding indexes by card, seat and trick. Run the model after validating those fields.
        let logits = infer()?;
        let n = free_cards.len();
        let mut allowed = vec![[false; 3]; n];
        let mut lg = vec![[0.0f32; 3]; n];
        let mut masks = vec![0u8; n];
        for (t, &card_idx) in free_cards.iter().enumerate() {
            let c = Card(card_idx);
            // When `dead_cap > 0` (mid-hand reconnect with missing tricks), normalize each card's
            // opponent logits by subtracting lse3(raw) so sum_{j<3} exp(lg[t][j]) = 1.0, balanced
            // against the dead-bin logit 0.0.
            let row_norm = if dead_cap > 0 {
                let raw = logits[card_idx as usize];
                let mut f_raw = [f32::NEG_INFINITY; 3];
                for j in 0..3 {
                    if raw[j].is_finite() {
                        f_raw[j] = raw[j];
                    }
                }
                let nrm = lse3(f_raw);
                if nrm.is_finite() { nrm } else { 0.0 }
            } else {
                0.0
            };
            for j in 0..3 {
                // Residual capacity zero forbids the edge.
                let mut ok = caps[j] > 0;
                if (view.void_mask[opps[j]] & (1u8 << (c.suit_idx() as u8))) != 0 {
                    ok = false;
                }
                if view.only_penalty_trick0[opps[j]] && !c.is_penalty() {
                    ok = false;
                }
                if missing_tricks > 0 {
                    // Unseen 2♣ must have been played on trick 0 (dead bin only).
                    if card_idx == TWO_CLUBS_INDEX {
                        ok = false;
                    }
                    // Outgoing pass cards can only belong to `passed_to` (or dead bin).
                    if let Some(to) = view.passed_to {
                        if view.passed_out.contains(c) && opps[j] != to {
                            ok = false;
                        }
                    }
                }
                allowed[t][j] = ok;
                if ok {
                    masks[t] |= 1u8 << j;
                    let v = logits[card_idx as usize][j];
                    if !v.is_finite() {
                        return ierr("non-finite logit");
                    }
                    lg[t][j] = v - row_norm;
                }
            }
        }
        let mut prepared = Self::from_parts_validated(
            my,
            base,
            free_cards,
            caps,
            allowed,
            lg,
            masks,
            scratch.as_deref_mut(),
        )?;
        prepared.opp_seats = [opps[0] as u8, opps[1] as u8, opps[2] as u8];
        Ok(prepared)
    }

    /// Low-level constructor over already-validated parts (small pools / tests).
    /// `caps` are residual capacities in relative-opponent order and must sum
    /// to `free_cards.len()`.
    pub fn from_parts(
        my_seat: usize,
        base_hands: [CardSet; 4],
        free_cards: Vec<u8>,
        caps: [usize; 3],
        allowed: Vec<[bool; 3]>,
        logits: Vec<[f32; 3]>,
    ) -> Result<Self, InconsistentObservation> {
        if my_seat > 3 {
            return ierr("seat out of range");
        }
        if free_cards.len() != allowed.len() || free_cards.len() != logits.len() {
            return ierr("parts length mismatch");
        }
        if caps.iter().any(|&c| c > 13) || caps.iter().sum::<usize>() != free_cards.len() {
            return ierr("capacities do not sum to free pool");
        }
        let mut occupied = 0u64;
        for hand in base_hands {
            if hand.0 & (!FULL_DECK_BITS | occupied) != 0 {
                return ierr("invalid or overlapping locked hands");
            }
            occupied |= hand.0;
        }
        for (i, &card) in free_cards.iter().enumerate() {
            if card >= 52 || occupied & (1u64 << card) != 0 {
                return ierr("invalid or duplicate free card");
            }
            occupied |= 1u64 << card;
            if (0..3).any(|j| allowed[i][j] && !logits[i][j].is_finite()) {
                return ierr("non-finite logit");
            }
        }
        let mut masks = vec![0u8; free_cards.len()];
        for t in 0..free_cards.len() {
            for j in 0..3 {
                if allowed[t][j] {
                    masks[t] |= 1u8 << j;
                }
            }
        }
        let opps: [usize; 3] = [(my_seat + 1) & 3, (my_seat + 2) & 3, (my_seat + 3) & 3];
        let mut p = Self::from_parts_validated(
            my_seat, base_hands, free_cards, caps, allowed, logits, masks, None,
        )?;
        p.opp_seats = [opps[0] as u8, opps[1] as u8, opps[2] as u8];
        Ok(p)
    }

    #[allow(clippy::too_many_arguments)]
    fn from_parts_validated(
        my: usize,
        base: [CardSet; 4],
        free_cards: Vec<u8>,
        caps: [usize; 3],
        allowed: Vec<[bool; 3]>,
        lg: Vec<[f32; 3]>,
        masks: Vec<u8>,
        scratch: Option<&mut Vec<f32>>,
    ) -> Result<Self, InconsistentObservation> {
        let n = free_cards.len();
        let (c0, c1, c2) = (caps[0], caps[1], caps[2]);
        let dead_cap = n.saturating_sub(c0 + c1 + c2);
        if dead_cap == 0 {
            let sb = c1 + 1;
            let sa = (c0 + 1) * sb;
            let total = (n + 1) * sa;
            // Compute the DP directly in the caller's scratch when supplied so
            // repeated calls avoid workspace churn, then snapshot the owned DP table.
            let dp = if let Some(s) = scratch {
                s.clear();
                s.resize(total, f32::NEG_INFINITY);
                compute_dp_into(s, &lg, &allowed, caps, n, sb, sa);
                s.clone()
            } else {
                let mut dp = vec![f32::NEG_INFINITY; total];
                compute_dp_into(&mut dp, &lg, &allowed, caps, n, sb, sa);
                dp
            };
            let log_z = dp[n * sa + c0 * sb + c1];
            if !log_z.is_finite() {
                return ierr("infeasible: no assignment satisfies all hard constraints");
            }
            return Ok(Self {
                my_seat: my as u8,
                base_hands: base,
                free_cards,
                capacities_rel: caps,
                allowed_masks: masks,
                logits: lg,
                dp,
                dp_c0: c0,
                dp_c1: c1,
                dp_c2: 0,
                dead_cap: 0,
                log_z,
                opp_seats: [0, 0, 0],
            });
        }

        // Exact 4-bin DP for mid-hand reconnects (`dead_cap > 0`):
        // state `(t, a, b, c)` with `d = t - a - b - c <= dead_cap`.
        let sc = c2 + 1;
        let sb = (c1 + 1) * sc;
        let sa = (c0 + 1) * sb;
        let total = (n + 1) * sa;
        let dp = if let Some(s) = scratch {
            s.clear();
            s.resize(total, f32::NEG_INFINITY);
            compute_dp4_into(s, &lg, &allowed, caps, dead_cap, n, sc, sb, sa);
            s.clone()
        } else {
            let mut dp = vec![f32::NEG_INFINITY; total];
            compute_dp4_into(&mut dp, &lg, &allowed, caps, dead_cap, n, sc, sb, sa);
            dp
        };
        let log_z = dp[n * sa + c0 * sb + c1 * sc + c2];
        if !log_z.is_finite() {
            return ierr("infeasible: no assignment satisfies all hard constraints");
        }
        Ok(Self {
            my_seat: my as u8,
            base_hands: base,
            free_cards,
            capacities_rel: caps,
            allowed_masks: masks,
            logits: lg,
            dp,
            dp_c0: c0,
            dp_c1: c1,
            dp_c2: c2,
            dead_cap,
            log_z,
            opp_seats: [0, 0, 0],
        })
    }

    fn dp_index(&self, t: usize, a: usize, b: usize) -> usize {
        let sb = self.dp_c1 + 1;
        let sa = (self.dp_c0 + 1) * sb;
        t * sa + a * sb + b
    }

    fn dp4_index(&self, t: usize, a: usize, b: usize, c: usize) -> usize {
        let sc = self.dp_c2 + 1;
        let sb = (self.dp_c1 + 1) * sc;
        let sa = (self.dp_c0 + 1) * sb;
        t * sa + a * sb + b * sc + c
    }

    /// Draw one iid world (backward ancestral sampling).
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> SampledWorld {
        let mut scratch = SampleScratch::default();
        self.sample_with_scratch(rng, &mut scratch)
    }
    pub fn sample_with_scratch<R: Rng + ?Sized>(
        &self,
        rng: &mut R,
        scratch: &mut SampleScratch,
    ) -> SampledWorld {
        self.sample_with_scratch_u(rng, scratch, None)
    }

    fn sample_with_scratch_u<R: Rng + ?Sized>(
        &self,
        rng: &mut R,
        scratch: &mut SampleScratch,
        first_u: Option<f32>,
    ) -> SampledWorld {
        let n = self.free_cards.len();
        let (c0, c1) = (self.dp_c0, self.dp_c1);
        let c2 = self.capacities_rel[2];
        let mut hands = self.base_hands;
        if self.dead_cap > 0 {
            let mut a = c0;
            let mut b = c1;
            let mut c = c2;
            for t in (1..=n).rev() {
                let d = t - a - b - c;
                let mask = self.allowed_masks[t - 1];
                let mut v = [f32::NEG_INFINITY; 4];
                if a > 0 && (mask & 1) != 0 {
                    let p = self.dp[self.dp4_index(t - 1, a - 1, b, c)];
                    if p.is_finite() {
                        v[0] = p + self.logits[t - 1][0];
                    }
                }
                if b > 0 && (mask & 2) != 0 {
                    let p = self.dp[self.dp4_index(t - 1, a, b - 1, c)];
                    if p.is_finite() {
                        v[1] = p + self.logits[t - 1][1];
                    }
                }
                if c > 0 && (mask & 4) != 0 {
                    let p = self.dp[self.dp4_index(t - 1, a, b, c - 1)];
                    if p.is_finite() {
                        v[2] = p + self.logits[t - 1][2];
                    }
                }
                if d > 0 {
                    let p = self.dp[self.dp4_index(t - 1, a, b, c)];
                    if p.is_finite() {
                        v[3] = p;
                    }
                }
                scratch.pred = v;
                let m = v[0].max(v[1]).max(v[2]).max(v[3]);
                debug_assert!(m.is_finite());
                let mut e = [0.0f32; 4];
                let mut sum = 0.0f32;
                let mut last_positive = 3usize;
                for j in 0..4 {
                    if v[j].is_finite() {
                        e[j] = (v[j] - m).exp();
                        sum += e[j];
                        last_positive = j;
                    }
                }
                let r = if t == n {
                    if let Some(u) = first_u {
                        u * sum.max(f32::MIN_POSITIVE)
                    } else {
                        rng.gen_range(0.0..sum.max(f32::MIN_POSITIVE))
                    }
                } else {
                    rng.gen_range(0.0..sum.max(f32::MIN_POSITIVE))
                };
                let mut cum = 0.0f32;
                let mut chosen = last_positive;
                for j in 0..4 {
                    if e[j] > 0.0 {
                        cum += e[j];
                        if r < cum {
                            chosen = j;
                            break;
                        }
                    }
                }
                match chosen {
                    0 => {
                        a -= 1;
                        hands[self.opp_seats[0] as usize].insert(Card(self.free_cards[t - 1]));
                    }
                    1 => {
                        b -= 1;
                        hands[self.opp_seats[1] as usize].insert(Card(self.free_cards[t - 1]));
                    }
                    2 => {
                        c -= 1;
                        hands[self.opp_seats[2] as usize].insert(Card(self.free_cards[t - 1]));
                    }
                    _ => {
                        // Dead bin: card was played during a missing trick.
                    }
                }
                scratch.counts = [a, b, c];
            }
            return SampledWorld { hands, weight: 1.0 };
        }
        let mut a = c0;
        let mut b = c1;
        // owner per free card index
        let mut owners = [0u8; 52];
        for t in (1..=n).rev() {
            let k = t - a - b;
            let mut v = [f32::NEG_INFINITY; 3];
            if a > 0 && (self.allowed_masks[t - 1] & 1) != 0 {
                let p = self.dp[self.dp_index(t - 1, a - 1, b)];
                if p.is_finite() {
                    v[0] = p + self.logits[t - 1][0];
                }
            }
            if b > 0 && (self.allowed_masks[t - 1] & 2) != 0 {
                let p = self.dp[self.dp_index(t - 1, a, b - 1)];
                if p.is_finite() {
                    v[1] = p + self.logits[t - 1][1];
                }
            }
            if k >= 1 && (self.allowed_masks[t - 1] & 4) != 0 {
                let p = self.dp[self.dp_index(t - 1, a, b)];
                if p.is_finite() {
                    v[2] = p + self.logits[t - 1][2];
                }
            }
            scratch.pred = [v[0], v[1], v[2], 0.0];
            let m = v[0].max(v[1]).max(v[2]);
            debug_assert!(m.is_finite());
            let mut e = [0.0f32; 3];
            let mut sum = 0.0f32;
            let mut last_positive = 0usize;
            for j in 0..3 {
                if v[j].is_finite() {
                    e[j] = (v[j] - m).exp();
                    sum += e[j];
                    last_positive = j;
                }
            }
            // Categorical draw; use systematic stratified uniform on step t == n (Q♠ when free).
            let r = if t == n {
                if let Some(u) = first_u {
                    u * sum.max(f32::MIN_POSITIVE)
                } else {
                    rng.gen_range(0.0..sum.max(f32::MIN_POSITIVE))
                }
            } else {
                rng.gen_range(0.0..sum.max(f32::MIN_POSITIVE))
            };
            let mut cum = 0.0f32;
            let mut chosen = last_positive;
            for j in 0..3 {
                if e[j] > 0.0 {
                    cum += e[j];
                    if r < cum {
                        chosen = j;
                        break;
                    }
                }
            }
            owners[self.free_cards[t - 1] as usize] = chosen as u8;
            match chosen {
                0 => a -= 1,
                1 => b -= 1,
                _ => {}
            }
            scratch.counts = [a, b, k];
            let _ = c2;
        }
        for (t, &card) in self.free_cards.iter().enumerate() {
            let _ = t;
            let opp = self.opp_seats[owners[card as usize] as usize] as usize;
            hands[opp].insert(Card(card));
        }
        SampledWorld { hands, weight: 1.0 }
    }
    pub fn sample_worlds<R: Rng + ?Sized>(&self, count: usize, rng: &mut R) -> Vec<SampledWorld> {
        let mut out = Vec::with_capacity(count);
        let mut scratch = SampleScratch::default();
        for _ in 0..count {
            out.push(self.sample_with_scratch(rng, &mut scratch));
        }
        out
    }

    /// Zero-cost exact systematic stratification on the final free card (Q♠ when free):
    /// preserves the exact posterior expectation while eliminating binomial owner variance.
    pub fn sample_worlds_stratified<R: Rng + ?Sized>(
        &self,
        count: usize,
        rng: &mut R,
    ) -> Vec<SampledWorld> {
        let mut out = Vec::with_capacity(count);
        let mut scratch = SampleScratch::default();
        if count <= 1 || self.free_cards.is_empty() {
            for _ in 0..count {
                out.push(self.sample_with_scratch(rng, &mut scratch));
            }
            return out;
        }
        let u0: f32 = rng.gen_range(0.0f32..1.0f32);
        let inv_n = 1.0f32 / (count as f32);
        let mut strata: Vec<f32> = (0..count).map(|i| ((i as f32) + u0) * inv_n).collect();
        // Fisher-Yates shuffle so prefix/block slices (e.g. Round-1 racing, DD blocks) are unbiased.
        for k in (1..strata.len()).rev() {
            strata.swap(k, rng.gen_range(0..=k));
        }
        for u in strata {
            out.push(self.sample_with_scratch_u(rng, &mut scratch, Some(u)));
        }
        out
    }

    /// Exact owner marginals via forward-backward DP (validation only).
    pub fn owner_marginals(&self) -> Vec<[f32; 3]> {
        let n = self.free_cards.len();
        let (c0, c1, c2) = (
            self.capacities_rel[0],
            self.capacities_rel[1],
            self.capacities_rel[2],
        );
        if self.dead_cap > 0 {
            let dead_cap = self.dead_cap;
            let sc = c2 + 1;
            let sb = (c1 + 1) * sc;
            let sa = (c0 + 1) * sb;
            let idx = |t: usize, a: usize, b: usize, c: usize| t * sa + a * sb + b * sc + c;
            let mut h = vec![f32::NEG_INFINITY; (n + 1) * sa];
            h[idx(n, c0, c1, c2)] = 0.0;
            for t in (0..n).rev() {
                for a in 0..=c0.min(t) {
                    for b in 0..=c1.min(t - a) {
                        let rem = t - a - b;
                        let c_min = rem.saturating_sub(dead_cap);
                        let c_max = c2.min(rem);
                        for c in c_min..=c_max {
                            let d = rem - c;
                            let mut v = [f32::NEG_INFINITY; 4];
                            for j in 0..3 {
                                if (self.allowed_masks[t] & (1u8 << j)) == 0 {
                                    continue;
                                }
                                let na = a + (j == 0) as usize;
                                let nb = b + (j == 1) as usize;
                                let nc = c + (j == 2) as usize;
                                if na > c0 || nb > c1 || nc > c2 {
                                    continue;
                                }
                                let nxt = h[idx(t + 1, na, nb, nc)];
                                if nxt.is_finite() {
                                    v[j] = self.logits[t][j] + nxt;
                                }
                            }
                            if d + 1 <= dead_cap {
                                let nxt = h[idx(t + 1, a, b, c)];
                                if nxt.is_finite() {
                                    v[3] = nxt;
                                }
                            }
                            h[idx(t, a, b, c)] = lse4(v);
                        }
                    }
                }
            }
            let mut out = vec![[0.0f32; 3]; n];
            for t in 0..n {
                for a in 0..=c0.min(t) {
                    for b in 0..=c1.min(t - a) {
                        let rem = t - a - b;
                        let c_min = rem.saturating_sub(dead_cap);
                        let c_max = c2.min(rem);
                        for c in c_min..=c_max {
                            let ft = self.dp[idx(t, a, b, c)];
                            if !ft.is_finite() {
                                continue;
                            }
                            for j in 0..3 {
                                if (self.allowed_masks[t] & (1u8 << j)) == 0 {
                                    continue;
                                }
                                let na = a + (j == 0) as usize;
                                let nb = b + (j == 1) as usize;
                                let nc = c + (j == 2) as usize;
                                if na > c0 || nb > c1 || nc > c2 {
                                    continue;
                                }
                                let hn = h[idx(t + 1, na, nb, nc)];
                                if !hn.is_finite() {
                                    continue;
                                }
                                out[t][j] += (ft + self.logits[t][j] + hn - self.log_z).exp();
                            }
                        }
                    }
                }
            }
            return out;
        }
        let sb = c1 + 1;
        let sa = (c0 + 1) * sb;
        let idx = |t: usize, a: usize, b: usize| t * sa + a * sb + b;
        let mut h = vec![f32::NEG_INFINITY; (n + 1) * sa];
        h[idx(n, c0, c1)] = 0.0;
        for t in (0..n).rev() {
            for a in 0..=c0 {
                for b in 0..=c1 {
                    let k = t as isize - a as isize - b as isize;
                    if k < 0 || k as usize > c2 {
                        continue;
                    }
                    let mut v = [f32::NEG_INFINITY; 3];
                    for j in 0..3 {
                        if (self.allowed_masks[t] & (1u8 << j)) == 0 {
                            continue;
                        }
                        let (na, nb) = (a + (j == 0) as usize, b + (j == 1) as usize);
                        let nk = k as usize + (j == 2) as usize;
                        if na > c0 || nb > c1 || nk > c2 {
                            continue;
                        }
                        let nxt = h[idx(t + 1, na, nb)];
                        if nxt.is_finite() {
                            v[j] = self.logits[t][j] + nxt;
                        }
                    }
                    h[idx(t, a, b)] = lse3(v);
                }
            }
        }
        let mut out = vec![[0.0f32; 3]; n];
        for t in 0..n {
            for a in 0..=c0 {
                for b in 0..=c1 {
                    let k = t as isize - a as isize - b as isize;
                    if k < 0 || k as usize > c2 {
                        continue;
                    }
                    let ft = self.dp[idx(t, a, b)];
                    if !ft.is_finite() {
                        continue;
                    }
                    for j in 0..3 {
                        if (self.allowed_masks[t] & (1u8 << j)) == 0 {
                            continue;
                        }
                        let (na, nb) = (a + (j == 0) as usize, b + (j == 1) as usize);
                        if na > c0 || nb > c1 {
                            continue;
                        }
                        let hn = h[idx(t + 1, na, nb)];
                        if !hn.is_finite() {
                            continue;
                        }
                        out[t][j] += (ft + self.logits[t][j] + hn - self.log_z).exp();
                    }
                }
            }
        }
        out
    }
}

#[inline]
fn lse4(v: [f32; 4]) -> f32 {
    let m = v[0].max(v[1]).max(v[2]).max(v[3]);
    if !m.is_finite() {
        return f32::NEG_INFINITY;
    }
    let mut sum = 0.0f32;
    for x in v {
        if x.is_finite() {
            sum += (x - m).exp();
        }
    }
    m + sum.ln()
}

fn compute_dp_into(
    f: &mut [f32],
    logits: &[[f32; 3]],
    allowed: &[[bool; 3]],
    caps: [usize; 3],
    n: usize,
    sb: usize,
    sa: usize,
) {
    let (c0, c1, c2) = (caps[0], caps[1], caps[2]);
    let idx = |t: usize, a: usize, b: usize| t * sa + a * sb + b;
    for x in f.iter_mut() {
        *x = f32::NEG_INFINITY;
    }
    f[idx(0, 0, 0)] = 0.0;
    for t in 1..=n {
        for a in 0..=c0.min(t) {
            for b in 0..=c1.min(t - a) {
                let k = t - a - b;
                if k > c2 {
                    continue;
                }
                let mut v = [f32::NEG_INFINITY; 3];
                if a > 0 && allowed[t - 1][0] {
                    let p = f[idx(t - 1, a - 1, b)];
                    if p.is_finite() {
                        v[0] = p + logits[t - 1][0];
                    }
                }
                if b > 0 && allowed[t - 1][1] {
                    let p = f[idx(t - 1, a, b - 1)];
                    if p.is_finite() {
                        v[1] = p + logits[t - 1][1];
                    }
                }
                if k >= 1 && allowed[t - 1][2] {
                    let p = f[idx(t - 1, a, b)];
                    if p.is_finite() {
                        v[2] = p + logits[t - 1][2];
                    }
                }
                f[idx(t, a, b)] = lse3(v);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_dp4_into(
    f: &mut [f32],
    logits: &[[f32; 3]],
    allowed: &[[bool; 3]],
    caps: [usize; 3],
    dead_cap: usize,
    n: usize,
    sc: usize,
    sb: usize,
    sa: usize,
) {
    let (c0, c1, c2) = (caps[0], caps[1], caps[2]);
    let idx = |t: usize, a: usize, b: usize, c: usize| t * sa + a * sb + b * sc + c;
    for x in f.iter_mut() {
        *x = f32::NEG_INFINITY;
    }
    f[idx(0, 0, 0, 0)] = 0.0;
    for t in 1..=n {
        let a_max = c0.min(t);
        for a in 0..=a_max {
            let b_max = c1.min(t - a);
            for b in 0..=b_max {
                let rem = t - a - b;
                let c_min = rem.saturating_sub(dead_cap);
                let c_max = c2.min(rem);
                for c in c_min..=c_max {
                    let d = rem - c;
                    let mut v = [f32::NEG_INFINITY; 4];
                    if a > 0 && allowed[t - 1][0] {
                        let p = f[idx(t - 1, a - 1, b, c)];
                        if p.is_finite() {
                            v[0] = p + logits[t - 1][0];
                        }
                    }
                    if b > 0 && allowed[t - 1][1] {
                        let p = f[idx(t - 1, a, b - 1, c)];
                        if p.is_finite() {
                            v[1] = p + logits[t - 1][1];
                        }
                    }
                    if c > 0 && allowed[t - 1][2] {
                        let p = f[idx(t - 1, a, b, c - 1)];
                        if p.is_finite() {
                            v[2] = p + logits[t - 1][2];
                        }
                    }
                    if d > 0 {
                        let p = f[idx(t - 1, a, b, c)];
                        if p.is_finite() {
                            v[3] = p;
                        }
                    }
                    f[idx(t, a, b, c)] = lse4(v);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::game::{Deal, HandState};
    use rand::SeedableRng;
    use rand::rngs::SmallRng;

    fn brute(logits: &[[f32; 3]], allowed: &[[bool; 3]], caps: [usize; 3]) -> (f32, Vec<f64>) {
        // Enumerate all assignments recursively; returns (logZ, marginal sums weighted by exp).
        let n = logits.len();
        let mut worlds: Vec<(f64, Vec<usize>)> = Vec::new();
        fn rec(
            t: usize,
            rem: [usize; 3],
            cur: &mut Vec<usize>,
            logits: &[[f32; 3]],
            allowed: &[[bool; 3]],
            out: &mut Vec<(f64, Vec<usize>)>,
        ) {
            if t == logits.len() {
                if rem.iter().all(|&x| x == 0) {
                    let s: f32 = cur.iter().enumerate().map(|(i, &j)| logits[i][j]).sum();
                    out.push((s as f64, cur.clone()));
                }
                return;
            }
            for j in 0..3 {
                if allowed[t][j] && rem[j] > 0 {
                    cur.push(j);
                    let mut r2 = rem;
                    r2[j] -= 1;
                    rec(t + 1, r2, cur, logits, allowed, out);
                    cur.pop();
                }
            }
        }
        rec(0, caps, &mut Vec::new(), logits, allowed, &mut worlds);
        if worlds.is_empty() {
            return (f32::NEG_INFINITY, vec![]);
        }
        let max = worlds.iter().map(|w| w.0).fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = worlds.iter().map(|w| (w.0 - max).exp()).sum();
        let logz = (max + z.ln()) as f32;
        let mut marg = vec![0.0f64; n * 3];
        for (s, assign) in &worlds {
            let w = (s - max).exp() / z;
            for (t, &j) in assign.iter().enumerate() {
                marg[t * 3 + j] += w;
            }
        }
        (logz, marg)
    }

    #[test]
    fn dp_matches_exhaustive_enumeration() {
        // Several capacity configurations incl. zero-capacity axis.
        let cases: [([usize; 3], u64); 4] = [
            ([2, 1, 1], 7),
            ([0, 2, 1], 11),
            ([3, 0, 2], 13),
            ([1, 2, 3], 17),
        ];
        for (caps, seed) in cases {
            let n: usize = caps.iter().sum();
            let mut rng = SmallRng::seed_from_u64(seed);
            let logits: Vec<[f32; 3]> = (0..n)
                .map(|_| {
                    [
                        rng.gen_range(-2.0..2.0),
                        rng.gen_range(-2.0..2.0),
                        rng.gen_range(-2.0..2.0),
                    ]
                })
                .collect();
            let allowed: Vec<[bool; 3]> = (0..n)
                .map(|t| {
                    let mut a = [true; 3];
                    if t % 3 == 0 {
                        a[(t / 3) % 3] = false;
                    }
                    a
                })
                .collect();
            let (blogz, bmarg) = brute(&logits, &allowed, caps);
            let dlz = dp_log_z(&logits, &allowed, caps);
            assert!(
                (dlz - blogz).abs() < 1e-4,
                "caps {caps:?}: dp {dlz} brute {blogz}"
            );
            // Marginals via PreparedBelief forward-backward.
            let base = [CardSet::EMPTY; 4];
            let free: Vec<u8> = (0..n as u8).collect();
            let prep =
                PreparedBelief::from_parts(0, base, free, caps, allowed.clone(), logits.clone());
            let prep = match prep {
                Ok(p) => p,
                Err(_) => continue,
            };
            assert!((prep.log_z - blogz).abs() < 1e-4);
            let marg = prep.owner_marginals();
            for t in 0..n {
                for j in 0..3 {
                    assert!(
                        (marg[t][j] as f64 - bmarg[t * 3 + j]).abs() < 1e-4,
                        "marginal t{t} j{j}: {} vs {}",
                        marg[t][j],
                        bmarg[t * 3 + j]
                    );
                }
            }
        }
    }

    #[test]
    fn invalid_parts_are_rejected_before_sampling() {
        for free in [vec![0, 0], vec![52, 1]] {
            assert!(
                PreparedBelief::from_parts(
                    0,
                    [CardSet::EMPTY; 4],
                    free,
                    [1, 1, 0],
                    vec![[true; 3]; 2],
                    vec![[0.; 3]; 2]
                )
                .is_err()
            );
        }
        assert_eq!(
            dp_log_z(&[[0.; 3]], &[], [usize::MAX, 2, 0]),
            f32::NEG_INFINITY
        );
        let deal = Deal::random(&mut SmallRng::seed_from_u64(19));
        let s = HandState::new(deal, PassDirection::Hold, [0; 4], 100);
        let net =
            IhbnModel::load(include_bytes!("../../tests/fixtures/v5_belief_golden.ihbn")).unwrap();
        let mut v = s.view_for(s.current_player());
        v.trick_len = 4;
        assert!(
            PreparedBelief::prepare_with_model(&v, &net, crate::ml::ModelRules::CardGamesIo100)
                .is_err()
        );
        v.trick_len = 0;
        v.received = v.unseen_cards();
        assert!(PreparedBelief::prepare(&v, &[[0.; 3]; 52]).is_err());
    }

    #[test]
    fn globally_infeasible_and_uniform() {
        // Every card has a local edge (to opp0) but capacity for opp0 is 1 < 2 cards.
        let logits = vec![[0.0f32; 3]; 2];
        let allowed = vec![[true, false, false], [true, false, false]];
        let caps = [1, 1, 0];
        assert_eq!(dp_log_z(&logits, &allowed, caps), f32::NEG_INFINITY);
        let base = [CardSet::EMPTY; 4];
        assert!(PreparedBelief::from_parts(0, base, vec![0, 1], caps, allowed, logits).is_err());
        // Unrestricted uniform: N=6, caps 2,2,2 -> logZ = log(90).
        let logits = vec![[0.0f32; 3]; 6];
        let allowed = vec![[true; 3]; 6];
        let lz = dp_log_z(&logits, &allowed, [2, 2, 2]);
        assert!((lz - 90f32.ln()).abs() < 1e-5, "{lz}");
        // Empty pool.
        let lz0 = dp_log_z(&[], &[], [0, 0, 0]);
        assert_eq!(lz0, 0.0);
    }

    #[test]
    fn categorical_frequencies_vs_marginals() {
        let n = 6usize;
        let caps = [2, 2, 2];
        let logits: Vec<[f32; 3]> = (0..n)
            .map(|t| [t as f32 * 0.3 - 0.5, 0.2 - t as f32 * 0.1, 0.0])
            .collect();
        let allowed = vec![[true; 3]; n];
        let base = [CardSet::EMPTY; 4];
        let free: Vec<u8> = (0..n as u8).collect();
        let prep = PreparedBelief::from_parts(1, base, free, caps, allowed, logits).unwrap();
        let marg = prep.owner_marginals();
        // Opponent seats relative to my=1: [2,3,0]
        let mut rng = SmallRng::seed_from_u64(99);
        let draws = 30_000usize;
        let mut counts = vec![[0usize; 3]; n];
        for _ in 0..draws {
            let w = prep.sample(&mut rng);
            assert_eq!(w.weight, 1.0);
            for t in 0..n {
                let card = prep.free_cards[t];
                for j in 0..3 {
                    if w.hands[prep.opp_seats[j] as usize].contains(Card(card)) {
                        counts[t][j] += 1;
                    }
                }
            }
        }
        for t in 0..n {
            for j in 0..3 {
                let freq = counts[t][j] as f32 / draws as f32;
                assert!(
                    (freq - marg[t][j]).abs() < 0.02,
                    "t{t} j{j}: {freq} vs {}",
                    marg[t][j]
                );
            }
        }
    }

    #[test]
    fn view_based_100k_worlds_zero_violations() {
        let mut hands = [CardSet::EMPTY; 4];
        for i in 0..52u8 {
            hands[(i % 4) as usize].insert(Card(i));
        }
        let deal = Deal { hands };
        let mut st = HandState::new(deal, PassDirection::Left, [10, 20, 30, 40], 100);
        let passes: [[Card; 3]; 4] = [
            [Card(4), Card(8), Card(12)],
            [Card(1), Card(5), Card(9)],
            [Card(2), Card(6), Card(10)],
            [Card(3), Card(7), Card(11)],
        ];
        st.apply_passes(passes);
        for _ in 0..6 {
            let legal = st.legal_moves_for_current();
            let c = legal.first().unwrap();
            st.play_card(c);
        }
        let view = st.view_for(2);
        let mut logits = [[0.0f32; 3]; 52];
        let mut rng = SmallRng::seed_from_u64(5);
        for row in logits.iter_mut() {
            *row = [
                rng.gen_range(-1.0..1.0),
                rng.gen_range(-1.0..1.0),
                rng.gen_range(-1.0..1.0),
            ];
        }
        let prep = PreparedBelief::prepare(&view, &logits).unwrap();
        assert!(prep.log_z.is_finite());
        let mut scratch = Vec::new();
        let _prep2 = PreparedBelief::prepare_with_scratch(&view, &logits, &mut scratch).unwrap();
        let mut rng2 = SmallRng::seed_from_u64(123);
        let mut ss = SampleScratch::default();
        for _ in 0..100_000 {
            let w = prep.sample_with_scratch(&mut rng2, &mut ss);
            assert_eq!(w.weight, 1.0);
            // Partition of the deck, exact sizes, my hand, voids, penalty-only.
            let mut union = 0u64;
            for s in 0..4 {
                assert_eq!(w.hands[s].len() as u8, view.hand_sizes[s], "size seat {s}");
                assert!(union & w.hands[s].0 == 0);
                union |= w.hands[s].0;
            }
            assert_eq!(union, FULL_DECK_BITS & !view.played.0);
            assert_eq!(w.hands[view.seat], view.hand);
            for s in 0..4 {
                for suit in Suit::ALL {
                    if view.is_void(s, suit) {
                        assert!(!w.hands[s].has_suit(suit), "void violated seat {s}");
                    }
                }
                if view.only_penalty_trick0[s] {
                    for c in w.hands[s].iter() {
                        assert!(c.is_penalty(), "penalty-only violated");
                    }
                }
            }
            // Outbound locks.
            if let Some(to) = view.passed_to {
                for c in view.known_passed_remaining().iter() {
                    assert!(w.hands[to].contains(c), "outbound lock violated");
                }
            }
        }
    }

    #[test]
    fn missing_tricks_reconnect_4bin_dp_and_sampling() {
        let mut hands = [CardSet::EMPTY; 4];
        for i in 0..52u8 {
            hands[(i % 4) as usize].insert(Card(i));
        }
        let deal = Deal { hands };
        let mut st = HandState::new(deal, PassDirection::Left, [0; 4], 100);
        let passes: [[Card; 3]; 4] = [
            [Card(4), Card(8), Card(12)],
            [Card(1), Card(5), Card(9)],
            [Card(2), Card(6), Card(10)],
            [Card(3), Card(7), Card(11)],
        ];
        st.apply_passes(passes);
        // Play 3 complete tricks (12 cards) plus 1 card of trick 3.
        for _ in 0..13 {
            let c = st.legal_moves_for_current().first().unwrap();
            st.play_card(c);
        }
        let full_view = st.view_for(st.current_player());
        // Simulate a reconnect where the first 2 tricks (8 cards) were lost from history:
        // only trick 2 is in history (history_len = 1) while trick_idx = 3 (missing_tricks = 2).
        let mut recon = full_view.clone();
        let kept_trick = full_view.history[2];
        recon.history = [crate::core::CompletedTrick::default(); 13];
        recon.history[0] = kept_trick;
        recon.history_len = 1;
        recon.played = CardSet::EMPTY;
        recon.played_by = [CardSet::EMPTY; 4];
        for pos in 0..4 {
            let actor = (kept_trick.leader as usize + pos) & 3;
            let c = kept_trick.cards[pos];
            recon.played.insert(c);
            recon.played_by[actor].insert(c);
        }
        for pos in 0..recon.trick_len as usize {
            let actor = (recon.trick_leader + pos) & 3;
            let c = recon.trick_cards[pos];
            recon.played.insert(c);
            recon.played_by[actor].insert(c);
        }
        // Keep received/passed_out coherent with missing tricks (unknown if passed_out was played).
        recon.received = CardSet::EMPTY;
        recon.received_from = None;
        recon.only_penalty_trick0 = [false; 4];

        let mut logits = [[0.0f32; 3]; 52];
        let mut rng = SmallRng::seed_from_u64(42);
        for row in logits.iter_mut() {
            *row = [
                rng.gen_range(-1.0..1.0),
                rng.gen_range(-1.0..1.0),
                rng.gen_range(-1.0..1.0),
            ];
        }
        let prep = PreparedBelief::prepare(&recon, &logits)
            .expect("missing_tricks > 0 reconnect view should prepare cleanly");
        assert!(prep.log_z.is_finite());
        assert_eq!(prep.dead_cap, 8, "2 missing tricks = 8 dead cards");

        let marg = prep.owner_marginals();
        assert_eq!(marg.len(), prep.free_cards.len());
        // Sum of marginals per opponent column must equal residual capacity.
        for j in 0..3 {
            let col_sum: f32 = marg.iter().map(|r| r[j]).sum();
            assert!(
                (col_sum - prep.capacities_rel[j] as f32).abs() < 1e-2,
                "opp {j} marginal sum {col_sum} != cap {}",
                prep.capacities_rel[j]
            );
        }

        let worlds = prep.sample_worlds_stratified(500, &mut rng);
        assert_eq!(worlds.len(), 500);
        for w in &worlds {
            assert_eq!(w.hands[recon.seat], recon.hand);
            let mut union = 0u64;
            for s in 0..4 {
                assert_eq!(w.hands[s].len() as u8, recon.hand_sizes[s]);
                assert_eq!(union & w.hands[s].0, 0, "hands must be disjoint");
                assert_eq!(w.hands[s].0 & recon.played.0, 0, "no played cards in hands");
                union |= w.hands[s].0;
                for suit in Suit::ALL {
                    if recon.is_void(s, suit) {
                        assert!(!w.hands[s].has_suit(suit), "void violated seat {s}");
                    }
                }
            }
            // Unseen 2♣ must never be placed in any opponent's live hand (it's dead on trick 0).
            if !recon.played.contains(Card::TWO_CLUBS) && !recon.hand.contains(Card::TWO_CLUBS) {
                for s in 0..4 {
                    assert!(!w.hands[s].contains(Card::TWO_CLUBS));
                }
            }
            // Passed-out cards can only appear in passed_to's hand (or dead bin), never other opps.
            if let Some(to) = recon.passed_to {
                for c in recon.passed_out.iter() {
                    for s in 0..4 {
                        if s != to && s != recon.seat {
                            assert!(!w.hands[s].contains(c), "passed_out leaked to non-recipient");
                        }
                    }
                }
            }
        }
    }
}
