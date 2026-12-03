use crate::bots::{HeuristicBot, HeuristicWeights};
use crate::core::{
    resolve_trick, Bot, Card, CardSet, CompletedTrick, PassDirection, PlayerView, Rank, Suit,
    DEFAULT_TARGET_SCORE,
};
use crate::search::{GrandmasterBot, PimcConfig, SearchWeights};
use serde::{Deserialize, Serialize};

/// Format a `Card` as canonical ASCII code (e.g. `"QS"`, `"TH"`, `"2C"`, `"AS"`).
pub fn card_to_ascii(c: Card) -> String {
    let s = match c.suit() {
        Suit::Clubs => 'C',
        Suit::Diamonds => 'D',
        Suit::Spades => 'S',
        Suit::Hearts => 'H',
    };
    format!("{}{}", c.rank().char(), s)
}

/// Parse card in either ASCII format (`"QS"`, `"10H"`, `"TH"`) or CardGames.io CSS/JS format
/// (`"s12"`, `"h14"`, `"h1"`, `"c2"`).
pub fn parse_card_flexible(raw: &str) -> Option<Card> {
    let t = raw.trim();
    if let Some(c) = Card::parse(t) {
        return Some(c);
    }
    let bytes = t.as_bytes();
    if bytes.len() >= 2 && bytes.len() <= 3 {
        let suit = match (bytes[0] as char).to_ascii_lowercase() {
            'c' => Suit::Clubs,
            'd' => Suit::Diamonds,
            's' => Suit::Spades,
            'h' => Suit::Hearts,
            _ => return None,
        };
        let rank_num: u8 = t[1..].parse().ok()?;
        let rank = match rank_num {
            1 | 14 => Rank::Ace,
            2 => Rank::Two,
            3 => Rank::Three,
            4 => Rank::Four,
            5 => Rank::Five,
            6 => Rank::Six,
            7 => Rank::Seven,
            8 => Rank::Eight,
            9 => Rank::Nine,
            10 => Rank::Ten,
            11 => Rank::Jack,
            12 => Rank::Queen,
            13 => Rank::King,
            _ => return None,
        };
        return Some(Card::new(suit, rank));
    }
    None
}

fn parse_pass_dir(s: &str) -> PassDirection {
    match s.trim().to_ascii_lowercase().as_str() {
        "left" | "l" => PassDirection::Left,
        "right" | "r" => PassDirection::Right,
        "across" | "a" => PassDirection::Across,
        _ => PassDirection::Hold,
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct TrickInput {
    /// Seat index (0=bottom/me, 1=left, 2=top, 3=right) of the player who led this trick.
    pub leader: usize,
    /// Cards in play order starting from `leader`.
    pub cards: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EvalRequest {
    /// Bot tier: `"gen7"` (or `"heuristic"`), `"gm-fast"`, `"gm"`, `"gm-deep"`.
    #[serde(default = "default_bot_tier")]
    pub bot: String,
    /// `"pass"` or `"play"`.
    pub mode: String,
    /// Total match scores `[bottom(me), left, top, right]`.
    #[serde(default)]
    pub match_scores: [u16; 4],
    /// Target score (default 100).
    #[serde(default = "default_target")]
    pub target_score: u16,
    /// Pass direction for this hand: `"left"`, `"right"`, `"across"`, `"hold"`.
    #[serde(default = "default_pass_dir")]
    pub pass_dir: String,
    /// Seat 0 (human/bottom) current visible cards.
    pub hand: Vec<String>,
    /// Cards seat 0 passed out this hand (if any).
    #[serde(default)]
    pub passed_out: Vec<String>,
    /// Cards seat 0 received this hand (if any).
    #[serde(default)]
    pub received: Vec<String>,
    /// Completed tricks in chronological order.
    #[serde(default)]
    pub completed_tricks: Vec<TrickInput>,
    /// Current in-progress trick (0..=3 cards played before seat 0 acts).
    #[serde(default)]
    pub current_trick: Option<TrickInput>,
}

fn default_bot_tier() -> String {
    "gm".to_string()
}
fn default_target() -> u16 {
    DEFAULT_TARGET_SCORE
}
fn default_pass_dir() -> String {
    "hold".to_string()
}

#[derive(Debug, Clone, Serialize)]
pub struct PassCandidateDto {
    pub cards: [String; 3],
    pub score: f64,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct MoveCandidateDto {
    pub card: String,
    pub score: f64,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalResponse {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub mode: String,
    pub bot: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_pass: Option<[String; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pass_candidates: Option<Vec<PassCandidateDto>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_card: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub move_candidates: Option<Vec<MoveCandidateDto>>,
    pub hearts_broken: bool,
    pub hand_points: [u8; 4],
    pub tricks_played: u8,
    pub is_endgame_dd: bool,
    pub legal_moves: Vec<String>,
}

impl EvalResponse {
    fn err(mode: String, bot: String, msg: impl Into<String>) -> Self {
        Self {
            ok: false,
            error: Some(msg.into()),
            mode,
            bot,
            best_pass: None,
            pass_candidates: None,
            best_card: None,
            move_candidates: None,
            hearts_broken: false,
            hand_points: [0; 4],
            tricks_played: 0,
            is_endgame_dd: false,
            legal_moves: Vec::new(),
        }
    }
}

fn build_bot(tier: &str) -> (Box<dyn Bot>, u8) {
    let w = HeuristicWeights::gen7_champion();
    let sw = SearchWeights::v4_champion();
    match tier.trim().to_ascii_lowercase().as_str() {
        "gen7" | "heuristic" | "fast" => (Box::new(HeuristicBot::new("gen7", w)), 0),
        "gm-fast" => {
            let cfg = PimcConfig::fast();
            let dd = cfg.endgame_exact_cards;
            (Box::new(GrandmasterBot::with_search_weights("gm-fast", w, sw, cfg)), dd)
        }
        "gm-deep" | "deep" => {
            let cfg = PimcConfig::deep();
            let dd = cfg.endgame_exact_cards;
            (Box::new(GrandmasterBot::with_search_weights("gm-deep", w, sw, cfg)), dd)
        }
        "gm-ultra" | "ultra" | "max" => {
            let cfg = PimcConfig::ultra();
            let dd = cfg.endgame_exact_cards;
            (Box::new(GrandmasterBot::with_search_weights("gm-ultra", w, sw, cfg)), dd)
        }
        _ => {
            let cfg = PimcConfig::standard();
            let dd = cfg.endgame_exact_cards;
            (Box::new(GrandmasterBot::with_search_weights("gm", w, sw, cfg)), dd)
        }
    }
}

fn parse_card_set(list: &[String]) -> Result<CardSet, String> {
    let mut cs = CardSet::EMPTY;
    for raw in list {
        let c = parse_card_flexible(raw)
            .ok_or_else(|| format!("Invalid card identifier: '{}'", raw))?;
        cs.insert(c);
    }
    Ok(cs)
}

/// Evaluate a stateless public game-state JSON request using IronHeart v4.
pub fn evaluate_request(req: &EvalRequest) -> EvalResponse {
    let mode = req.mode.trim().to_ascii_lowercase();
    let bot_name = req.bot.trim().to_ascii_lowercase();
    let pass_dir = parse_pass_dir(&req.pass_dir);
    let target = if req.target_score == 0 {
        DEFAULT_TARGET_SCORE
    } else {
        req.target_score
    };

    let hand = match parse_card_set(&req.hand) {
        Ok(h) => h,
        Err(e) => return EvalResponse::err(mode, bot_name, e),
    };

    let (bot, dd_cards_thresh) = build_bot(&bot_name);

    if mode == "pass" {
        if hand.len() != 13 {
            return EvalResponse::err(
                mode,
                bot_name,
                format!("Pass mode requires 13 cards in hand, got {}", hand.len()),
            );
        }
        if pass_dir == PassDirection::Hold {
            return EvalResponse::err(mode, bot_name, "Pass mode called on Hold hand");
        }
        let ranked = bot.explain_pass(0, hand, pass_dir, req.match_scores, target);
        if ranked.is_empty() {
            return EvalResponse::err(mode, bot_name, "No pass candidates returned");
        }
        let best = [
            card_to_ascii(ranked[0].cards[0]),
            card_to_ascii(ranked[0].cards[1]),
            card_to_ascii(ranked[0].cards[2]),
        ];
        let cands: Vec<PassCandidateDto> = ranked
            .into_iter()
            .take(5)
            .map(|p| PassCandidateDto {
                cards: [
                    card_to_ascii(p.cards[0]),
                    card_to_ascii(p.cards[1]),
                    card_to_ascii(p.cards[2]),
                ],
                score: p.score,
                reason: p.reason,
            })
            .collect();
        return EvalResponse {
            ok: true,
            error: None,
            mode,
            bot: bot.name().to_string(),
            best_pass: Some(best),
            pass_candidates: Some(cands),
            best_card: None,
            move_candidates: None,
            hearts_broken: false,
            hand_points: [0; 4],
            tricks_played: 0,
            is_endgame_dd: false,
            legal_moves: Vec::new(),
        };
    }

    if mode != "play" {
        return EvalResponse::err(mode, bot_name, "mode must be 'pass' or 'play'");
    }

    if hand.is_empty() {
        return EvalResponse::err(mode, bot_name, "Hand is empty");
    }

    let passed_out = match parse_card_set(&req.passed_out) {
        Ok(cs) => cs,
        Err(e) => return EvalResponse::err(mode, bot_name, e),
    };
    let received = match parse_card_set(&req.received) {
        Ok(cs) => cs,
        Err(e) => return EvalResponse::err(mode, bot_name, e),
    };

    // Reconstruct strictly legal imperfect-information PlayerView from public trick history.
    let mut played = CardSet::EMPTY;
    let mut played_by = [CardSet::EMPTY; 4];
    let mut void_mask = [0u8; 4];
    let mut only_penalty_trick0 = [false; 4];
    let mut hand_sizes = [13u8; 4];
    let mut hearts_broken = false;
    let mut hand_points = [0u8; 4];
    let mut history = [CompletedTrick::default(); 13];
    let mut history_len = 0u8;

    for (t_idx, tr) in req.completed_tricks.iter().enumerate() {
        if t_idx >= 13 || tr.cards.len() != 4 {
            return EvalResponse::err(
                mode,
                bot_name,
                format!("Completed trick {} must have 4 cards", t_idx),
            );
        }
        let leader = tr.leader & 3;
        let mut cards = [Card::from_index(0); 4];
        for (i, raw) in tr.cards.iter().enumerate() {
            let c = match parse_card_flexible(raw) {
                Some(c) => c,
                None => return EvalResponse::err(mode, bot_name, format!("Bad card '{}'", raw)),
            };
            let p = (leader + i) & 3;
            if i == 0 {
                if t_idx >= 1 && !hearts_broken && c.suit() == Suit::Hearts {
                    void_mask[p] |= (1u8 << (Suit::Clubs as u8))
                        | (1u8 << (Suit::Diamonds as u8))
                        | (1u8 << (Suit::Spades as u8));
                }
            } else {
                let lead_suit = cards[0].suit();
                if c.suit() != lead_suit {
                    void_mask[p] |= 1u8 << (lead_suit as u8);
                    if t_idx == 0 && c.is_penalty() {
                        only_penalty_trick0[p] = true;
                    }
                }
            }
            if c.is_heart() {
                hearts_broken = true;
            }
            cards[i] = c;
            played.insert(c);
            played_by[p].insert(c);
            hand_sizes[p] = hand_sizes[p].saturating_sub(1);
        }
        let (winner, pts) = resolve_trick(leader, cards);
        hand_points[winner] += pts;
        history[history_len as usize] = CompletedTrick {
            leader: leader as u8,
            winner: winner as u8,
            points: pts,
            cards,
        };
        history_len += 1;
    }

    let trick_idx = history_len;
    let mut trick_leader = if history_len > 0 {
        history[history_len as usize - 1].winner as usize
    } else {
        0
    };
    let mut trick_cards = [Card::from_index(0); 4];
    let mut trick_len = 0u8;

    if let Some(cur) = &req.current_trick {
        if !cur.cards.is_empty() {
            if cur.cards.len() >= 4 {
                return EvalResponse::err(
                    mode,
                    bot_name,
                    "current_trick must have 0..=3 cards before seat 0 plays",
                );
            }
            trick_leader = cur.leader & 3;
            for (i, raw) in cur.cards.iter().enumerate() {
                let c = match parse_card_flexible(raw) {
                    Some(c) => c,
                    None => {
                        return EvalResponse::err(mode, bot_name, format!("Bad card '{}'", raw))
                    }
                };
                let p = (trick_leader + i) & 3;
                if i == 0 {
                    if trick_idx >= 1 && !hearts_broken && c.suit() == Suit::Hearts {
                        void_mask[p] |= (1u8 << (Suit::Clubs as u8))
                            | (1u8 << (Suit::Diamonds as u8))
                            | (1u8 << (Suit::Spades as u8));
                    }
                } else {
                    let lead_suit = trick_cards[0].suit();
                    if c.suit() != lead_suit {
                        void_mask[p] |= 1u8 << (lead_suit as u8);
                        if trick_idx == 0 && c.is_penalty() {
                            only_penalty_trick0[p] = true;
                        }
                    }
                }
                if c.is_heart() {
                    hearts_broken = true;
                }
                trick_cards[i] = c;
                played.insert(c);
                played_by[p].insert(c);
                hand_sizes[p] = hand_sizes[p].saturating_sub(1);
                trick_len += 1;
            }
        }
    }

    // Remove any already-played cards from `hand` defensively in case DOM animation lagged slightly.
    let clean_hand = hand.difference(played);
    if clean_hand.is_empty() {
        return EvalResponse::err(mode, bot_name, "No unplayed cards left in hand");
    }
    hand_sizes[0] = clean_hand.len() as u8;

    let initial_hand = clean_hand.union(played_by[0]);
    let view = PlayerView {
        seat: 0,
        hand: clean_hand,
        initial_hand,
        pass_dir,
        passed_out,
        passed_to: pass_dir.recipient(0),
        received,
        received_from: pass_dir.sender(0),
        played,
        played_by,
        void_mask,
        hand_sizes,
        only_penalty_trick0,
        trick_idx,
        trick_leader,
        trick_cards,
        trick_len,
        hearts_broken,
        hand_points,
        match_scores: req.match_scores,
        target_score: target,
        history,
        history_len,
    };

    let legal = view.legal_moves();
    let legal_list: Vec<String> = legal.iter().map(card_to_ascii).collect();
    if legal.is_empty() {
        return EvalResponse::err(mode, bot_name, "No legal moves found for reconstructed view");
    }

    let unplayed_cards: u8 = hand_sizes.iter().sum();
    let is_endgame_dd = dd_cards_thresh > 0 && unplayed_cards <= dd_cards_thresh;

    let ranked = bot.explain_play(&view);
    if ranked.is_empty() {
        return EvalResponse::err(mode, bot_name, "No move candidates returned");
    }
    let best_card = card_to_ascii(ranked[0].card);
    let move_candidates: Vec<MoveCandidateDto> = ranked
        .into_iter()
        .take(5)
        .map(|m| MoveCandidateDto {
            card: card_to_ascii(m.card),
            score: m.score,
            reason: m.reason,
        })
        .collect();

    EvalResponse {
        ok: true,
        error: None,
        mode,
        bot: bot.name().to_string(),
        best_pass: None,
        pass_candidates: None,
        best_card: Some(best_card),
        move_candidates: Some(move_candidates),
        hearts_broken,
        hand_points,
        tricks_played: history_len,
        is_endgame_dd,
        legal_moves: legal_list,
    }
}

/// Convenience JSON-in / JSON-out entry point shared by WASM and local HTTP server.
pub fn evaluate_json(input: &str) -> String {
    match serde_json::from_str::<EvalRequest>(input) {
        Ok(req) => {
            let resp = evaluate_request(&req);
            serde_json::to_string(&resp)
                .unwrap_or_else(|e| format!("{{\"ok\":false,\"error\":\"{}\"}}", e))
        }
        Err(e) => {
            let resp = EvalResponse::err("unknown".into(), "unknown".into(), format!("Bad JSON: {}", e));
            serde_json::to_string(&resp)
                .unwrap_or_else(|_| "{\"ok\":false,\"error\":\"Serialization error\"}".into())
        }
    }
}
