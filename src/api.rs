use crate::bots::nnue::{PassRankerNet, PlayPolicyValueNet};
use crate::bots::{HeuristicBot, HeuristicWeights};
use crate::core::utility::{choose_moon_option, moon_choice_utilities};
use crate::core::{
    Bot, Card, CardSet, CompletedTrick, DEFAULT_TARGET_SCORE, MatchObjective, PassDirection,
    PlayerView, Rank, Suit, resolve_trick,
};
use crate::ml::ihbn::IhbnModel;
use crate::ml::v4_infer::V4TransformerNet;
use crate::search::{GrandmasterBot, PimcConfig, SearchWeights};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};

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
        // Unknown / unobserved direction: never guess "left" (that would lock
        // 3 passed cards onto the wrong seat). Treat as Hold so no pass clues
        // are inferred and no cards are locked.
        _ => PassDirection::Hold,
    }
}

fn parse_objective(s: &str) -> MatchObjective {
    MatchObjective::parse(s)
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
    pub match_scores: [i16; 4],
    /// Target score (default 100).
    #[serde(default)]
    pub target_score: u16,
    /// Pass direction for this hand: `"left"`, `"right"`, `"across"`, `"hold"`
    /// (unknown/unobserved values are handled as `"hold"` — no pass clues).
    #[serde(default = "default_pass_dir")]
    pub pass_dir: String,
    /// Match objective: `"winner_take_all"` (default) or `"playok_pairwise"`.
    #[serde(default)]
    pub objective: String,
    /// PlayOK moon rule: shooter chooses `-26` vs `+26` optimally.
    #[serde(default)]
    pub allow_moon_minus_26: Option<bool>,
    /// Optional explicit override for whether Q♠ breaks hearts (defaults to `allow_moon_minus_26`,
    /// matching PlayOK where Q♠ breaks hearts and CardGames.io where only Hearts break hearts).
    #[serde(default)]
    pub qs_breaks_hearts: Option<bool>,
    /// Moon shooter seat (0..=3) for `mode: "moon_choice"` (defaults to 0 = self).
    #[serde(default)]
    pub shooter: usize,
    /// Seat 0 (human/bottom) current visible cards (optional for `mode: "moon_choice"`).
    #[serde(default)]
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
    /// Optional remaining player match clock in milliseconds (e.g. PlayOK 7-minute timer).
    /// When provided, `GrandmasterBot::apply_clock_guardrails` smoothly throttles adaptive search
    /// depth as time drops below 120s / 60s / 25s.
    #[serde(default)]
    pub time_remaining_ms: Option<u64>,
}

fn default_bot_tier() -> String {
    "gm".to_string()
}
fn api_table_rules(name: &str, target: u16) -> (MatchObjective, u16, bool) {
    let profile = name.trim().to_ascii_lowercase();
    let playok = matches!(profile.as_str(), "playok" | "playok75" | "playok75_wta" | "playok_shared_first" | "playok75_pairwise");
    let target = match (target, playok) {
        (0, true) => 75,
        (0, false) => DEFAULT_TARGET_SCORE,
        (n, _) => n,
    };
    (parse_objective(&profile), target, playok)
}
// Older PlayOK clients send the WTA objective and identify their table via the queen rule.
fn effective_wta(objective: MatchObjective, queen_breaks: bool) -> MatchObjective {
    match objective {
        MatchObjective::WinnerTakeAll if queen_breaks => MatchObjective::PlayOkSharedFirst,
        other => other,
    }
}

fn default_pass_dir() -> String {
    "hold".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct MoonChoiceRequest {
    #[serde(default)]
    pub match_scores: [i16; 4],
    #[serde(default)]
    pub target_score: u16,
    #[serde(default)]
    pub objective: String,
    /// Moon shooter seat (default 0 = self/bottom).
    #[serde(default)]
    pub shooter: usize,
    #[serde(default)]
    pub seat: Option<usize>,
    #[serde(default)]
    pub allow_moon_minus_26: Option<bool>,
    #[serde(default)]
    pub qs_breaks_hearts: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MoonChoiceResponse {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// `-1` = `-26` from self, `+1` = `+26` to opponents.
    pub choice: i8,
    pub choice_name: String,
    pub objective: String,
    pub shooter: usize,
    pub minus_26_utility: [f32; 4],
    pub plus_26_utility: [f32; 4],
    pub best_utility: [f32; 4],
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
    pub pass_dir_fallback: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_card: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub move_candidates: Option<Vec<MoveCandidateDto>>,
    pub hearts_broken: bool,
    pub hand_points: [u8; 4],
    pub tricks_played: u8,
    pub is_endgame_dd: bool,
    pub legal_moves: Vec<String>,
    #[serde(default)]
    pub objective: String,
    #[serde(default)]
    pub allow_moon_minus_26: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moon_choice: Option<i8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub minus_26_utility: Option<[f32; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plus_26_utility: Option<[f32; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loaded_models: Option<LoadedModels>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clock_tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dd_budget_ms: Option<u64>,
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
            pass_dir_fallback: None,
            best_card: None,
            move_candidates: None,
            hearts_broken: false,
            hand_points: [0; 4],
            tricks_played: 0,
            is_endgame_dd: false,
            legal_moves: Vec::new(),
            objective: "winner_take_all".to_string(),
            allow_moon_minus_26: false,
            moon_choice: None,
            minus_26_utility: None,
            plus_26_utility: None,
            loaded_models: Some(loaded_models()),
            clock_tier: None,
            dd_budget_ms: None,
        }
    }
}

// ==========================================================================
// Optional neural (`.ihbn`) model registry
//
// The WASM browser engine (`src/wasm.rs`) and the native local server
// (`src/cli/server.rs`) both hot-load trained models through the three
// `load_*_model` functions below, which validate the bytes with the
// canonical loaders (`IhbnModel::from_ihbn_bytes` /
// `PlayPolicyValueNet::from_ihbn_bytes` / `PassRankerNet::from_ihbn_bytes`)
// and store the result in process-global slots. `build_bot` snapshots the
// slots (cheap `Arc` clones) and attaches any that are present to the
// `GrandmasterBot` via `with_neural_models`. When nothing is loaded every
// slot is `None`, `build_bot` skips the call entirely, and behavior is
// byte-for-byte the pre-neural heuristic/PIMC engine.
//
// Signatures return `Result<String, String>` rather than
// `Result<String, JsValue>`: this crate has no wasm-bindgen dependency
// (the extension instantiates the module with an empty import object, so
// raw C-ABI exports in `wasm.rs` are the JS surface). The `String` is a
// JSON object (`{"ok":true,...}` / on error the `Err` string).
// ==========================================================================

static BELIEF_MODEL: Mutex<Option<Arc<IhbnModel>>> = Mutex::new(None);
static PLAY_MODEL: Mutex<Option<Arc<PlayPolicyValueNet>>> = Mutex::new(None);
static PASS_MODEL: Mutex<Option<Arc<PassRankerNet>>> = Mutex::new(None);
static ROOT_TRANSFORMER_MODEL: Mutex<Option<Arc<V4TransformerNet>>> = Mutex::new(None);
static HUMAN_PLAY_MODEL: Mutex<Option<Arc<PlayPolicyValueNet>>> = Mutex::new(None);

/// Which optional neural models are currently loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct LoadedModels {
    pub belief: bool,
    pub play: bool,
    pub pass: bool,
}

fn slot_is_some<T>(slot: &Mutex<Option<T>>) -> bool {
    slot.lock().map(|g| g.is_some()).unwrap_or(false)
}

/// Snapshot of which neural models are currently loaded.
pub fn loaded_models() -> LoadedModels {
    LoadedModels {
        belief: slot_is_some(&BELIEF_MODEL),
        play: slot_is_some(&PLAY_MODEL),
        pass: slot_is_some(&PASS_MODEL),
    }
}

/// JSON status of the loaded neural models: `{"belief":bool,"play":bool,"pass":bool}`.
pub fn loaded_models_json() -> String {
    let m = loaded_models();
    format!(
        "{{\"belief\":{},\"play\":{},\"pass\":{}}}",
        m.belief, m.play, m.pass
    )
}

/// Unload all neural models (tests / engine reset). Evaluations after this
/// call use the plain heuristic/PIMC bot again.
pub fn clear_loaded_models() {
    if let Ok(mut g) = BELIEF_MODEL.lock() {
        *g = None;
    }
    if let Ok(mut g) = PLAY_MODEL.lock() {
        *g = None;
    }
    if let Ok(mut g) = PASS_MODEL.lock() {
        *g = None;
    }
    if let Ok(mut g) = ROOT_TRANSFORMER_MODEL.lock() {
        *g = None;
    }
    if let Ok(mut g) = HUMAN_PLAY_MODEL.lock() {
        *g = None;
    }
}

fn load_ok_json(kind: &str, bytes_len: usize) -> String {
    format!(
        "{{\"ok\":true,\"model\":\"{}\",\"bytes\":{},\"loaded_models\":{}}}",
        kind,
        bytes_len,
        loaded_models_json()
    )
}

/// Validate `.ihbn` bytes as a belief model and hot-load them. Replaces
/// any previously loaded belief model.
pub fn load_belief_model(bytes: &[u8]) -> Result<String, String> {
    let model = IhbnModel::from_ihbn_bytes(bytes).map_err(|e| e.0)?;
    model.validate_belief().map_err(|e| e.0)?;
    *BELIEF_MODEL
        .lock()
        .map_err(|_| "belief model registry poisoned".to_string())? = Some(Arc::new(model));
    Ok(load_ok_json("belief", bytes.len()))
}

/// Validate `.ihbn` bytes as a play policy/value model (v1, v2, v3, or v4 Student)
/// and hot-load them. Replaces any previously loaded play model.
pub fn load_play_model(bytes: &[u8]) -> Result<String, String> {
    let net = PlayPolicyValueNet::from_ihbn_bytes(bytes)?;
    *PLAY_MODEL
        .lock()
        .map_err(|_| "play model registry poisoned".to_string())? = Some(Arc::new(net));
    Ok(load_ok_json("play", bytes.len()))
}

/// Validate `.ihbn` bytes as a pass ranker model and hot-load them.
/// Replaces any previously loaded pass model.
pub fn load_pass_model(bytes: &[u8]) -> Result<String, String> {
    let net = PassRankerNet::from_ihbn_bytes(bytes)?;
    *PASS_MODEL
        .lock()
        .map_err(|_| "pass model registry poisoned".to_string())? = Some(Arc::new(net));
    Ok(load_ok_json("pass", bytes.len()))
}

/// Validate `.ihbn` bytes as a V4 direct root Transformer (`MODEL_KIND_PLAY_TRANSFORMER`,
/// `ARCH_ID_PLAY_V4_TRANSFORMER`) and hot-load them. Replaces any previously loaded
/// root transformer model without affecting the rollout `PLAY_MODEL` slot.
pub fn load_root_transformer_model(bytes: &[u8]) -> Result<String, String> {
    let net = V4TransformerNet::from_ihbn_bytes(bytes)?;
    *ROOT_TRANSFORMER_MODEL
        .lock()
        .map_err(|_| "root transformer model registry poisoned".to_string())? = Some(Arc::new(net));
    Ok(load_ok_json("root_transformer", bytes.len()))
}

/// Whether an optional V4 Root Transformer model is currently loaded.
pub fn has_root_transformer_model() -> bool {
    slot_is_some(&ROOT_TRANSFORMER_MODEL)
}

/// Cheap `Arc` snapshot of the currently loaded V4 Root Transformer model (if any).
pub fn root_transformer_model() -> Option<Arc<V4TransformerNet>> {
    ROOT_TRANSFORMER_MODEL.lock().ok().and_then(|g| g.clone())
}

/// Validate `.ihbn` bytes as a human-opponent play policy model (`PlayPolicyValueNet`)
/// and hot-load them into `HUMAN_PLAY_MODEL`. Does not affect focal `PLAY_MODEL`.
pub fn load_human_play_model(bytes: &[u8]) -> Result<String, String> {
    let net = PlayPolicyValueNet::from_ihbn_bytes(bytes)?;
    *HUMAN_PLAY_MODEL
        .lock()
        .map_err(|_| "human play model registry poisoned".to_string())? = Some(Arc::new(net));
    Ok(load_ok_json("human_play", bytes.len()))
}

/// Whether an optional human-opponent play model is currently loaded.
pub fn has_human_play_model() -> bool {
    slot_is_some(&HUMAN_PLAY_MODEL)
}

/// Cheap `Arc` snapshot of the currently loaded human-opponent play model (if any).
pub fn human_play_model() -> Option<Arc<PlayPolicyValueNet>> {
    HUMAN_PLAY_MODEL.lock().ok().and_then(|g| g.clone())
}

/// Cheap snapshot of the currently loaded neural models for `build_bot`.
fn neural_models_snapshot() -> (
    Option<Arc<IhbnModel>>,
    Option<Arc<PlayPolicyValueNet>>,
    Option<Arc<PassRankerNet>>,
) {
    (
        BELIEF_MODEL.lock().ok().and_then(|g| g.clone()),
        PLAY_MODEL.lock().ok().and_then(|g| g.clone()),
        PASS_MODEL.lock().ok().and_then(|g| g.clone()),
    )
}

/// Attach any loaded neural models (belief, play, pass, optional V4 Root
/// Transformer, and optional human-opponent play model) to a `GrandmasterBot`.
/// No-op (same bot, zero extra work beyond uncontended lock checks) when none loaded.
fn attach_neural_models(mut bot: GrandmasterBot) -> GrandmasterBot {
    let (belief, play, pass) = neural_models_snapshot();
    if belief.is_some() || play.is_some() || pass.is_some() {
        bot = bot.with_neural_models(belief, play, pass);
    }
    if let Some(root_tf) = root_transformer_model() {
        bot = bot.with_root_transformer(root_tf);
    }
    if let Some(human_play) = human_play_model() {
        bot = bot.with_opp_human_play(human_play);
        if let Ok(raw) = std::env::var("IRONHEART_OPP_HUMAN_BLEND") {
            if let Ok(v) = raw.trim().parse::<f64>() {
                if v.is_finite() && v > 0.0 {
                    bot.cfg.opp_human_blend = v.clamp(0.0, 1.0);
                }
            }
        }
        if let Ok(raw) = std::env::var("IRONHEART_OPP_HUMAN_MOON_ONLY") {
            let s = raw.trim().to_ascii_lowercase();
            if matches!(s.as_str(), "1" | "true" | "yes" | "on") {
                bot.cfg.opp_human_moon_only = true;
            }
        }
    }
    bot
}

pub(crate) fn production_gm(
    tier: &str,
    objective: MatchObjective,
    minus: bool,
    _qs_breaks_hearts: bool,
) -> GrandmasterBot {
    let (label, cfg) = match tier {
        "gm-fast" => ("gm-fast", PimcConfig::fast()),
        "gm-deep" | "deep" => ("gm-deep", PimcConfig::deep()),
        "gm-ultra" | "ultra" | "max" => ("gm-ultra", PimcConfig::ultra()),
        _ => ("gm", PimcConfig::standard()),
    };
    let mut bot = GrandmasterBot::with_search_weights(
        label,
        HeuristicWeights::gen8_champion(),
        SearchWeights::v4_champion(),
        cfg,
    )
    .with_pass_rules(objective, minus);
    if cfg!(feature = "native")
        && !cfg!(target_arch = "wasm32")
        && matches!(label, "gm" | "gm-deep" | "gm-ultra")
    {
        bot.dd_lut = true;
        bot.dd_budget_ms = Some(108);
    }
    attach_neural_models(bot)
}

struct BuiltBot {
    bot: Box<dyn Bot>,
    dd_cards_thresh: u8,
    clock_tier: Option<String>,
    dd_budget_ms: Option<u64>,
}

fn build_bot(
    tier: &str,
    objective: MatchObjective,
    minus: bool,
    qs_breaks_hearts: bool,
    time_remaining_ms: Option<u64>,
    match_scores: [i16; 4],
    target_score: u16,
    cards_in_hand: u8,
) -> BuiltBot {
    match tier.trim().to_ascii_lowercase().as_str() {
        "gen7" => BuiltBot {
            bot: Box::new(HeuristicBot::gen7()),
            dd_cards_thresh: 0,
            clock_tier: None,
            dd_budget_ms: None,
        },
        "gen8" | "heuristic" | "fast" => BuiltBot {
            bot: Box::new(HeuristicBot::new("gen8", HeuristicWeights::gen8_champion())),
            dd_cards_thresh: 0,
            clock_tier: None,
            dd_budget_ms: None,
        },
        name => {
            let mut bot = production_gm(name, objective, minus, qs_breaks_hearts);
            let (clock_tier, dd_budget_ms) = if let Some(ms) = time_remaining_ms {
                let scores_u16 = match_scores.map(|s| s.max(0) as u16);
                let tier_label = bot.apply_clock_budget(ms, scores_u16, target_score, cards_in_hand);
                (Some(tier_label.to_string()), bot.dd_budget_ms)
            } else {
                (None, None)
            };
            let dd = bot.cfg.endgame_exact_cards;
            BuiltBot {
                bot: Box::new(bot),
                dd_cards_thresh: dd,
                clock_tier,
                dd_budget_ms,
            }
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
    let (objective, mut target, playok) = api_table_rules(&req.objective, req.target_score);

    let moon_request = matches!(mode.as_str(), "moon_choice" | "moon");
    let allow_moon_minus_26 = req.allow_moon_minus_26.unwrap_or(moon_request || playok);
    if req.target_score == 0 && allow_moon_minus_26 {
        target = 75;
    }
    let qs_breaks_hearts = req.qs_breaks_hearts.unwrap_or(allow_moon_minus_26);
    let objective = effective_wta(objective, qs_breaks_hearts);
    if moon_request {
        let shooter = req.shooter & 3;
        let (minus_u, plus_u) = moon_choice_utilities(req.match_scores, shooter, target, objective);
        let choice = if allow_moon_minus_26 {
            choose_moon_option(req.match_scores, shooter, target, objective)
        } else {
            1
        };
        return EvalResponse {
            ok: true,
            error: None,
            mode,
            bot: bot_name,
            best_pass: None,
            pass_candidates: None,
            pass_dir_fallback: None,
            best_card: None,
            move_candidates: None,
            hearts_broken: false,
            hand_points: [0; 4],
            tricks_played: 0,
            is_endgame_dd: false,
            legal_moves: Vec::new(),
            objective: objective.as_str().to_string(),
            allow_moon_minus_26,
            moon_choice: Some(choice),
            minus_26_utility: Some(minus_u),
            plus_26_utility: Some(plus_u),
            loaded_models: Some(loaded_models()),
            clock_tier: None,
            dd_budget_ms: None,
        };
    }

    let hand = match parse_card_set(&req.hand) {
        Ok(h) => h,
        Err(e) => return EvalResponse::err(mode, bot_name, e),
    };

    if mode == "pass" {
        if hand.len() != 13 {
            return EvalResponse::err(
                mode,
                bot_name,
                format!("Pass mode requires 13 cards in hand, got {}", hand.len()),
            );
        }
        let BuiltBot {
            bot,
            clock_tier,
            dd_budget_ms,
            ..
        } = build_bot(
            &bot_name,
            objective,
            allow_moon_minus_26,
            qs_breaks_hearts,
            req.time_remaining_ms,
            req.match_scores,
            target,
            13,
        );
        // PlayOK can prompt a 3-card pass without revealing `t.pc` in time (so the
        // bridge sends `pass_dir: "hold"` / `"unknown"`). Never hard-fail: evaluate
        // with the direction-symmetric `Across` pass and tag the response/reason.
        let pass_dir_fallback = pass_dir == PassDirection::Hold;
        let eval_pass_dir = if pass_dir_fallback {
            PassDirection::Across
        } else {
            pass_dir
        };
        let ranked = bot.explain_pass_for(crate::core::PassView {
            seat: 0,
            hand,
            pass_dir: eval_pass_dir,
            match_scores: req.match_scores,
            target_score: target,
            objective,
            allow_moon_minus_26,
            qs_breaks_hearts,
        });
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
            .map(|p| {
                let reason = if pass_dir_fallback {
                    if p.reason.is_empty() {
                        "direction-agnostic pass fallback (pass_dir=hold/unknown)".to_string()
                    } else {
                        format!(
                            "{} [direction-agnostic pass fallback: pass_dir=hold/unknown]",
                            p.reason
                        )
                    }
                } else {
                    p.reason
                };
                PassCandidateDto {
                    cards: [
                        card_to_ascii(p.cards[0]),
                        card_to_ascii(p.cards[1]),
                        card_to_ascii(p.cards[2]),
                    ],
                    score: p.score,
                    reason,
                }
            })
            .collect();
        return EvalResponse {
            ok: true,
            error: None,
            mode,
            bot: bot.name().to_string(),
            best_pass: Some(best),
            pass_candidates: Some(cands),
            pass_dir_fallback: if pass_dir_fallback { Some(true) } else { None },
            best_card: None,
            move_candidates: None,
            hearts_broken: false,
            hand_points: [0; 4],
            tricks_played: 0,
            is_endgame_dd: false,
            legal_moves: Vec::new(),
            objective: objective.as_str().to_string(),
            allow_moon_minus_26,
            moon_choice: None,
            minus_26_utility: None,
            plus_26_utility: None,
            loaded_models: Some(loaded_models()),
            clock_tier,
            dd_budget_ms,
        };
    }

    if mode != "play" {
        return EvalResponse::err(mode, bot_name, "mode must be 'pass' or 'play'");
    }

    if hand.is_empty() {
        return EvalResponse::err(mode, bot_name, "Hand is empty");
    }

    let (passed_out, received) = if pass_dir == PassDirection::Hold {
        // Unobserved/Hold pass direction: never carry stale pass memory cards
        // without a recipient/sender, which would fail PreparedBelief validation
        // and produce OOD Hold+pass features for PlayNet.
        (CardSet::EMPTY, CardSet::EMPTY)
    } else {
        let passed_out = match parse_card_set(&req.passed_out) {
            Ok(cs) => cs,
            Err(e) => return EvalResponse::err(mode, bot_name, e),
        };
        let received = match parse_card_set(&req.received) {
            Ok(cs) => cs,
            Err(e) => return EvalResponse::err(mode, bot_name, e),
        };
        (passed_out, received)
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

    // A forced heart lead establishes non-heart voids only with a complete prefix.
    // Decide after removing stale, already-played DOM cards from the visible hand.
    let mut forced_heart_voids = [0u8; 4];

    for (t_idx, tr) in req.completed_tricks.iter().enumerate() {
        if t_idx >= 13 || tr.cards.len() != 4 {
            return EvalResponse::err(
                mode,
                bot_name,
                format!("Completed trick {} must have 4 cards", t_idx),
            );
        }
        let leader = tr.leader;
        if leader > 3 || (t_idx > 0 && usize::from(history[t_idx - 1].winner) != leader) {
            return EvalResponse::err(mode, bot_name, "Invalid completed trick leader");
        }
        let mut cards = [Card::from_index(0); 4];
        for (i, raw) in tr.cards.iter().enumerate() {
            let c = match parse_card_flexible(raw) {
                Some(c) => c,
                None => return EvalResponse::err(mode, bot_name, format!("Bad card '{}'", raw)),
            };
            if played.contains(c) {
                return EvalResponse::err(mode, bot_name, format!("Duplicate public play {c}"));
            }
            let p = (leader + i) & 3;
            if i == 0 {
                if t_idx >= 1 && !hearts_broken && c.suit() == Suit::Hearts
                {
                    crate::core::rules::record_unbroken_heart_lead(
                        &mut forced_heart_voids[p], &mut only_penalty_trick0[p], qs_breaks_hearts);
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
            if crate::core::rules::breaks_hearts(c, qs_breaks_hearts) {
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

    let mut trick_idx = history_len;
    let mut trick_leader = if history_len > 0 {
        history[history_len as usize - 1].winner as usize
    } else {
        0
    };
    let mut trick_cards = [Card::from_index(0); 4];
    let mut trick_len = 0u8;

    if let Some(cur) = &req.current_trick {
        if cur.leader > 3 || (history_len > 0 && cur.leader != trick_leader) {
            return EvalResponse::err(mode, bot_name, "Invalid current trick leader");
        }
        trick_leader = cur.leader;
        if !cur.cards.is_empty() {
            if cur.cards.len() >= 4 {
                return EvalResponse::err(
                    mode,
                    bot_name,
                    "current_trick must have 0..=3 cards before seat 0 plays",
                );
            }
            for (i, raw) in cur.cards.iter().enumerate() {
                let c = match parse_card_flexible(raw) {
                    Some(c) => c,
                    None => {
                        return EvalResponse::err(mode, bot_name, format!("Bad card '{}'", raw));
                    }
                };
                if played.contains(c) {
                    return EvalResponse::err(mode, bot_name, format!("Duplicate public play {c}"));
                }
                let p = (trick_leader + i) & 3;
                if i == 0 {
                    if trick_idx >= 1
                        && !hearts_broken
                        && c.suit() == Suit::Hearts
                    {
                        crate::core::rules::record_unbroken_heart_lead(
                            &mut forced_heart_voids[p], &mut only_penalty_trick0[p], qs_breaks_hearts);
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
                if crate::core::rules::breaks_hearts(c, qs_breaks_hearts) {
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

    // Exact mid-hand reconnect normalization: account for unobserved prior tricks so all 4
    // seats have consistent remaining hand sizes and `trick_idx` matches remaining tricks.
    let seat0_observed = (clean_hand.len() as u8).saturating_add(played_by[0].len() as u8);
    let missing_tricks = 13u8.saturating_sub(seat0_observed);
    if missing_tricks > 0 {
        for p in 1..4 {
            hand_sizes[p] = hand_sizes[p].saturating_sub(missing_tricks);
        }
        only_penalty_trick0 = [false; 4];
        trick_idx = history_len.saturating_add(missing_tricks);
    } else {
        for p in 0..4 {
            void_mask[p] |= forced_heart_voids[p];
        }
        let first_card = if history_len > 0 {
            Some(history[0].cards[0])
        } else if trick_len > 0 {
            Some(trick_cards[0])
        } else {
            None
        };
        if first_card.is_some_and(|c| c != Card::TWO_CLUBS) {
            return EvalResponse::err(mode, bot_name, "Opening play must be 2C");
        }
    }

    if clean_hand.len() + played_by[0].len() > 13 || trick_idx >= 13 {
        return EvalResponse::err(
            mode,
            bot_name,
            "Hand size is inconsistent with public plays",
        );
    }
    if ((trick_leader + usize::from(trick_len)) & 3) != 0 {
        return EvalResponse::err(mode, bot_name, "Seat zero is not next to play");
    }
    if trick_idx == 0 && trick_len == 0 && !clean_hand.contains(Card::TWO_CLUBS) {
        return EvalResponse::err(mode, bot_name, "Opening leader must hold 2C");
    }
    let initial_hand = clean_hand
        .union(played_by[0])
        .difference(received)
        .union(passed_out);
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
        objective,
        allow_moon_minus_26,
        qs_breaks_hearts,
        history,
        history_len,
    };

    let legal = view.legal_moves();
    let legal_list: Vec<String> = legal.iter().map(card_to_ascii).collect();
    if legal.is_empty() {
        return EvalResponse::err(
            mode,
            bot_name,
            "No legal moves found for reconstructed view",
        );
    }

    let BuiltBot {
        bot,
        dd_cards_thresh,
        clock_tier,
        dd_budget_ms,
    } = build_bot(
        &bot_name,
        objective,
        allow_moon_minus_26,
        qs_breaks_hearts,
        req.time_remaining_ms,
        req.match_scores,
        target,
        clean_hand.len() as u8,
    );
    let _ = dd_cards_thresh;
    let ranked = bot.explain_play(&view);
    if ranked.is_empty() {
        return EvalResponse::err(mode, bot_name, "No move candidates returned");
    }
    let is_endgame_dd = ranked.first().is_some_and(|m| {
        m.reason.starts_with("DD-Exact")
            || m.reason.starts_with("DD-Blend")
            || m.reason.starts_with("DD-Mixed")
    });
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
        pass_dir_fallback: None,
        best_card: Some(best_card),
        move_candidates: Some(move_candidates),
        hearts_broken,
        hand_points,
        tricks_played: history_len,
        is_endgame_dd,
        legal_moves: legal_list,
        objective: objective.as_str().to_string(),
        allow_moon_minus_26,
        moon_choice: None,
        minus_26_utility: None,
        plus_26_utility: None,
        loaded_models: Some(loaded_models()),
        clock_tier,
        dd_budget_ms,
    }
}

/// Evaluate an optimal PlayOK moon choice (`-26` vs `+26`) from a JSON request.
pub fn evaluate_moon_choice(req: &MoonChoiceRequest) -> MoonChoiceResponse {
    let (objective, mut target, _) = api_table_rules(&req.objective, req.target_score);
    let minus = req.allow_moon_minus_26.unwrap_or(true);
    if req.target_score == 0 && minus {
        target = 75;
    }
    let objective = effective_wta(objective, req.qs_breaks_hearts.unwrap_or(minus));
    let shooter = req.seat.unwrap_or(req.shooter) & 3;
    let (minus_u, plus_u) = moon_choice_utilities(req.match_scores, shooter, target, objective);
    let choice = if minus {
        choose_moon_option(req.match_scores, shooter, target, objective)
    } else {
        1
    };
    MoonChoiceResponse {
        ok: true,
        error: None,
        choice,
        choice_name: if choice == 1 {
            "plus_26".to_string()
        } else {
            "minus_26".to_string()
        },
        objective: objective.as_str().to_string(),
        shooter,
        minus_26_utility: minus_u,
        plus_26_utility: plus_u,
        best_utility: if choice == 1 { plus_u } else { minus_u },
    }
}

fn panic_payload_to_string(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown internal panic".to_string()
    }
}

/// JSON-in / JSON-out moon-choice entry point shared by WASM and the server.
pub fn evaluate_moon_choice_json(input: &str) -> String {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        match serde_json::from_str::<MoonChoiceRequest>(input) {
            Ok(req) => {
                let resp = evaluate_moon_choice(&req);
                serde_json::to_string(&resp)
                    .unwrap_or_else(|e| format!("{{\"ok\":false,\"error\":\"{}\"}}", e))
            }
            Err(e) => {
                let resp = MoonChoiceResponse {
                    ok: false,
                    error: Some(format!("Bad JSON: {}", e)),
                    choice: 0,
                    choice_name: String::new(),
                    objective: "winner_take_all".to_string(),
                    shooter: 0,
                    minus_26_utility: [0.0; 4],
                    plus_26_utility: [0.0; 4],
                    best_utility: [0.0; 4],
                };
                serde_json::to_string(&resp)
                    .unwrap_or_else(|_| "{\"ok\":false,\"error\":\"Serialization error\"}".into())
            }
        }
    })) {
        Ok(json) => json,
        Err(payload) => {
            let msg = format!("Internal solver panic: {}", panic_payload_to_string(payload));
            serde_json::json!({ "ok": false, "error": msg }).to_string()
        }
    }
}

/// Convenience JSON-in / JSON-out entry point shared by WASM and local HTTP server.
pub fn evaluate_json(input: &str) -> String {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        match serde_json::from_str::<EvalRequest>(input) {
            Ok(req) => {
                let resp = evaluate_request(&req);
                serde_json::to_string(&resp)
                    .unwrap_or_else(|e| format!("{{\"ok\":false,\"error\":\"{}\"}}", e))
            }
            Err(e) => {
                let resp = EvalResponse::err(
                    "unknown".into(),
                    "unknown".into(),
                    format!("Bad JSON: {}", e),
                );
                serde_json::to_string(&resp)
                    .unwrap_or_else(|_| "{\"ok\":false,\"error\":\"Serialization error\"}".into())
            }
        }
    })) {
        Ok(json) => json,
        Err(payload) => {
            let msg = format!("Internal solver panic: {}", panic_payload_to_string(payload));
            serde_json::to_string(&EvalResponse::err(
                "unknown".into(),
                "unknown".into(),
                msg,
            ))
            .unwrap_or_else(|_| "{\"ok\":false,\"error\":\"Internal solver panic\"}".into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clocked_gm_enables_dd_budget_and_lut_on_native_high_tiers() {
        for (objective, minus, queen) in [
            (MatchObjective::WinnerTakeAll, true, true),
            (MatchObjective::WinnerTakeAll, false, true),
            (MatchObjective::WinnerTakeAll, true, false),
            (MatchObjective::PlayOkPairwise, true, true),
        ] {
            for tier in ["gm", "gm-ultra", "gm-fast", "gm-deep"] {
                let bot = production_gm(tier, objective, minus, queen);
                let enabled = matches!(tier, "gm" | "gm-deep" | "gm-ultra")
                    && cfg!(feature = "native")
                    && !cfg!(target_arch = "wasm32");
                assert_eq!(bot.dd_budget_ms, enabled.then_some(108));
                assert_eq!(bot.dd_lut, enabled);
            }
        }
    }

    #[test]
    fn negative_match_scores_deserialize_and_evaluate() {
        for scores in ["[-26,40,52,60]", "[-10,0,12,24]"] {
            let json = format!(
                r#"{{"bot":"gen7","mode":"play","match_scores":{},"target_score":100,"pass_dir":"unknown","hand":["2C","3C","4C","5C","6C","7C","8C","9C","10C","JC","QC","KC","AC"],"objective":"playok_pairwise","allow_moon_minus_26":true}}"#,
                scores
            );
            let out = evaluate_json(&json);
            assert!(
                out.contains("\"ok\":true"),
                "negative scores must evaluate cleanly: {out}"
            );
            assert!(out.contains("playok_pairwise"), "{out}");
        }
    }

    #[test]
    fn moon_choice_json_negative_scores() {
        let out = evaluate_moon_choice_json(
            r#"{"match_scores":[-26,40,52,60],"target_score":100,"objective":"playok_pairwise","shooter":0}"#,
        );
        assert!(out.contains("\"ok\":true"), "{out}");
        assert!(out.contains("\"choice\""), "{out}");
        assert!(out.contains("minus_26_utility"), "{out}");
    }

    static MODEL_REGISTRY_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn neural_model_loaders_validate_and_report_status() {
        // Serialize against any other test that touches the global registry.
        let _guard = MODEL_REGISTRY_TEST_LOCK.lock().unwrap();
        clear_loaded_models();
        assert_eq!(
            loaded_models_json(),
            r#"{"belief":false,"play":false,"pass":false}"#
        );
        // Invalid bytes are rejected and do not change the registry.
        assert!(load_belief_model(b"not an ihbn").is_err());
        assert!(load_play_model(b"not an ihbn").is_err());
        assert!(load_pass_model(&[0u8; 64]).is_err());
        assert!(load_root_transformer_model(b"not an ihbn").is_err());
        assert_eq!(
            loaded_models_json(),
            r#"{"belief":false,"play":false,"pass":false}"#
        );
        // The golden belief fixture loads and flips only the belief flag.
        let golden = include_bytes!("../tests/fixtures/v5_belief_golden.ihbn");
        let mut unsupported = golden.to_vec();
        unsupported[12..16].copy_from_slice(&99u32.to_le_bytes());
        assert!(load_belief_model(&unsupported).is_err());
        assert!(!loaded_models().belief);
        let ok = load_belief_model(golden).expect("golden belief model must load");
        assert!(ok.contains("\"ok\":true"), "{ok}");
        assert!(ok.contains("\"model\":\"belief\""), "{ok}");
        assert_eq!(
            loaded_models_json(),
            r#"{"belief":true,"play":false,"pass":false}"#
        );
        assert!(loaded_models().belief);
        // A known-valid belief model is rejected by the play/pass/root_transformer loaders.
        assert!(load_play_model(golden).is_err());
        assert!(load_pass_model(golden).is_err());
        assert!(load_root_transformer_model(golden).is_err());
        clear_loaded_models();
        assert_eq!(
            loaded_models_json(),
            r#"{"belief":false,"play":false,"pass":false}"#
        );
    }

    #[test]
    fn v4_student_and_root_transformer_loaders() {
        let _guard = MODEL_REGISTRY_TEST_LOCK.lock().unwrap();
        clear_loaded_models();
        assert!(!loaded_models().play);
        assert!(!has_root_transformer_model());
        assert!(root_transformer_model().is_none());

        // 1. Load a V4 Student model seamlessly through load_play_model
        let student_bytes = crate::bots::nnue::tests::build_synthetic_v4_student_ihbn(
            7701,
            crate::ml::obs::ModelRules::PlayOk75Pairwise,
            64,
            32,
            64,
            64,
            32,
            32,
            false,
            true,
        );
        // Root transformer loader rejects V4 Student bytes
        assert!(load_root_transformer_model(&student_bytes).is_err());
        let ok_play = load_play_model(&student_bytes).expect("V4 Student must load via load_play_model");
        assert!(ok_play.contains("\"ok\":true"), "{ok_play}");
        assert!(ok_play.contains("\"model\":\"play\""), "{ok_play}");
        assert!(loaded_models().play);
        assert!(!has_root_transformer_model());

        // Evaluate a live play JSON request with the V4 Student attached to gm-fast
        let req = r#"{
            "bot": "gm-fast",
            "mode": "play",
            "match_scores": [10, 20, 30, 15],
            "target_score": 75,
            "pass_dir": "hold",
            "objective": "playok_pairwise",
            "allow_moon_minus_26": true,
            "hand": ["4C","9C","4D","8D","9D","KD","5S","7S","JS","3H","7H","QH"],
            "completed_tricks": [],
            "current_trick": {"leader": 1, "cards": ["2S","TS","KS"]}
        }"#;
        let eval_out = evaluate_json(req);
        let v: serde_json::Value = serde_json::from_str(&eval_out).unwrap();
        assert_eq!(v["ok"], true, "V4 Student gm-fast eval failed: {eval_out}");

        // 2. Load a V4 Root Transformer through load_root_transformer_model
        let cfg = crate::ml::v4_infer::V4TransformerConfig {
            d_model: 64,
            n_heads: 4,
            head_dim: 16,
            d_ff: 128,
            n_hist_layers: 1,
            n_card_layers: 1,
            max_history_len: 52,
            qk_norm: true,
            utility_hidden: 32,
            utility_mode: crate::ml::v4_infer::UtilityComposeMode::Simplex,
            use_tactical_modulation: true,
            has_belief_head: true,
            n_reg_tokens: 3,
        };
        let root_bytes = crate::ml::v4_infer::tests::build_synthetic_v4_transformer(
            &cfg,
            crate::ml::obs::ModelRules::PlayOk75Pairwise,
            false,
            7702,
        );
        // Play loader rejects Root Transformer bytes
        assert!(load_play_model(&root_bytes).is_err());
        let ok_root = load_root_transformer_model(&root_bytes)
            .expect("V4 Root Transformer must load via load_root_transformer_model");
        assert!(ok_root.contains("\"ok\":true"), "{ok_root}");
        assert!(ok_root.contains("\"model\":\"root_transformer\""), "{ok_root}");
        assert!(has_root_transformer_model());
        assert!(root_transformer_model().is_some());

        // 3. Load an 8-descriptor PassNetV4Student seamlessly through load_pass_model
        let pass_v4_bytes = crate::bots::nnue::tests::build_synthetic_v4_pass_ihbn(
            7703,
            crate::ml::obs::ModelRules::PlayOk75Pairwise,
            128,
            192,
            Some(32),
            false,
            false,
        );
        assert!(load_play_model(&pass_v4_bytes).is_err());
        assert!(load_root_transformer_model(&pass_v4_bytes).is_err());
        let ok_pass = load_pass_model(&pass_v4_bytes)
            .expect("8-desc PassNetV4Student must load via load_pass_model");
        assert!(ok_pass.contains("\"ok\":true"), "{ok_pass}");
        assert!(ok_pass.contains("\"model\":\"pass\""), "{ok_pass}");
        assert!(loaded_models().pass);
        let pass_req = r#"{
            "bot": "gm-fast",
            "mode": "pass",
            "match_scores": [10, 20, 30, 15],
            "target_score": 75,
            "pass_dir": "left",
            "objective": "playok_pairwise",
            "allow_moon_minus_26": true,
            "hand": ["2C","5C","9C","AC","3D","8D","KD","4S","QS","AS","6H","TH","AH"]
        }"#;
        let pass_out = evaluate_json(pass_req);
        let pv: serde_json::Value = serde_json::from_str(&pass_out).unwrap();
        assert_eq!(pv["ok"], true, "V4 Pass Student eval failed: {pass_out}");
        assert_eq!(pv["best_pass"].as_array().unwrap().len(), 3);

        clear_loaded_models();
        assert!(!loaded_models().play);
        assert!(!loaded_models().pass);
        assert!(!has_root_transformer_model());
        assert!(root_transformer_model().is_none());
    }

    #[test]
    fn named_playok_table_defaults_to_75_wta_and_both_rules() {
        assert_eq!(api_table_rules("playok", 0), (MatchObjective::PlayOkSharedFirst, 75, true));
        assert_eq!(api_table_rules("playok75", 100), (MatchObjective::PlayOkSharedFirst, 100, true));
        let req = serde_json::json!({"mode":"play", "bot":"gen7", "objective":"playok",
            "hand":["QH","2H","5C","4C","9D","7D","JS","5S","3S","8H","3H","TC"],
            "completed_tricks":[{"leader":1,"cards":["2C","KC","QS","AC"]}]});
        let v: serde_json::Value = serde_json::from_str(&evaluate_json(&req.to_string())).unwrap();
        assert_eq!(v["hearts_broken"], true);
        assert_eq!(v["allow_moon_minus_26"], true);
        assert_eq!(v["objective"], "winner_take_all");
    }

    #[test]
    fn disabled_minus_is_respected_by_both_moon_endpoints() {
        let mut req = serde_json::json!({"mode":"moon", "target_score":75, "match_scores":[60,0,30,59], "shooter":0});
        for (minus, expected) in [(true, -1), (false, 1)] {
            req["allow_moon_minus_26"] = minus.into();
            let input = req.to_string();
            let plain: serde_json::Value =
                serde_json::from_str(&evaluate_moon_choice_json(&input)).unwrap();
            let general: serde_json::Value = serde_json::from_str(&evaluate_json(&input)).unwrap();
            assert_eq!(plain["choice"], expected);
            assert_eq!(general["moon_choice"], expected);
        }
    }

    #[test]
    fn rejects_invalid_public_play_before_search() {
        let base = serde_json::json!({"mode":"play", "bot":"gen7", "hand":["2C","3C","4C","5C","6C","7C","8C","9C","TC","JC","QC","KC","AC"]});
        for trick in [
            serde_json::json!({"leader":2,"cards":["2D","2D"]}),
            serde_json::json!({"leader":1,"cards":[]}),
            serde_json::json!({"leader":3,"cards":["2D"]}),
        ] {
            let mut request = base.clone();
            request["current_trick"] = trick;
            let response: serde_json::Value =
                serde_json::from_str(&evaluate_json(&request.to_string())).unwrap();
            assert_eq!(response["ok"], false);
            assert!(!response["error"].as_str().unwrap().contains("panic"));
        }
        let mut request = base;
        request["hand"][0] = "2D".into();
        let response: serde_json::Value =
            serde_json::from_str(&evaluate_json(&request.to_string())).unwrap();
        assert_eq!(response["ok"], false);
    }

    #[test]
    fn unknown_pass_dir_is_hold_not_left() {
        assert_eq!(parse_pass_dir("unknown"), PassDirection::Hold);
        assert_eq!(parse_pass_dir(""), PassDirection::Hold);
        assert_eq!(parse_pass_dir("left"), PassDirection::Left);
    }

    #[test]
    fn pass_mode_on_hold_falls_back_gracefully() {
        let hand = [
            "2C", "5C", "9C", "AC", "3D", "8D", "KD", "4S", "QS", "AS", "6H", "TH", "AH",
        ];
        let hand_json = serde_json::to_string(&hand).unwrap();
        for (bot, pass_dir) in [
            ("gen7", "hold"),
            ("gm-fast", "hold"),
            ("gen7", "unknown"),
            ("gen7", ""),
        ] {
            let req = format!(
                r#"{{"bot":"{bot}","mode":"pass","match_scores":[12,24,18,6],"target_score":75,"pass_dir":"{pass_dir}","hand":{hand_json},"objective":"playok_pairwise","allow_moon_minus_26":true}}"#
            );
            let out = evaluate_json(&req);
            let v: serde_json::Value =
                serde_json::from_str(&out).expect("response must be valid JSON");
            assert_eq!(
                v["ok"], true,
                "mode=pass with pass_dir={pass_dir} (bot={bot}) must never fail: {out}"
            );
            assert_eq!(v["pass_dir_fallback"], true, "{out}");
            let best = v["best_pass"]
                .as_array()
                .expect("best_pass must be a 3-card array");
            assert_eq!(best.len(), 3, "{out}");
            let mut seen = std::collections::HashSet::new();
            for item in best {
                let code = item.as_str().expect("card code string");
                assert!(
                    hand.contains(&code),
                    "passed card {code} must be in hand: {out}"
                );
                assert!(seen.insert(code), "passed cards must be distinct: {out}");
            }
            let cands = v["pass_candidates"]
                .as_array()
                .expect("pass_candidates must be present");
            assert!(!cands.is_empty(), "{out}");
            let reason = cands[0]["reason"].as_str().unwrap_or("");
            assert!(
                reason.contains("fallback"),
                "candidate reason must note direction-agnostic fallback: {reason}"
            );
        }
    }

    #[test]
    fn mid_hand_reconnect_without_completed_tricks_does_not_panic() {
        // Reproduces exact live PlayOK mid-hand page reload where Trick 1 was missed:
        // 12 cards in hand, completed_tricks=[], leading Trick 2 -> 40 cards in rem_pool!
        // Previously panicked at sampler.rs:378 (`index out of bounds: the len is 39`).
        let lead_trick2 = r#"{
            "bot": "gm-fast",
            "mode": "play",
            "match_scores": [0, 0, 0, 0],
            "target_score": 75,
            "pass_dir": "hold",
            "objective": "playok_pairwise",
            "allow_moon_minus_26": true,
            "hand": ["4C","9C","4D","8D","9D","KD","5S","7S","JS","3H","7H","QH"],
            "completed_tricks": [],
            "current_trick": null
        }"#;
        let out_lead = evaluate_json(lead_trick2);
        let v_lead: serde_json::Value = serde_json::from_str(&out_lead).unwrap();
        assert_eq!(v_lead["ok"], true, "Trick 2 mid-hand lead failed: {out_lead}");
        assert!(v_lead["best_card"].is_string(), "{out_lead}");

        // Mid-hand reconnect following 3 cards on Trick 2 (exact screenshot state!)
        let follow_trick2 = r#"{
            "bot": "gm-fast",
            "mode": "play",
            "match_scores": [0, 0, 0, 0],
            "target_score": 75,
            "pass_dir": "hold",
            "objective": "playok_pairwise",
            "allow_moon_minus_26": true,
            "hand": ["4C","9C","4D","8D","9D","KD","5S","7S","JS","3H","7H","QH"],
            "completed_tricks": [],
            "current_trick": {"leader": 1, "cards": ["2S","TS","KS"]}
        }"#;
        let out_follow = evaluate_json(follow_trick2);
        let v_follow: serde_json::Value = serde_json::from_str(&out_follow).unwrap();
        assert_eq!(
            v_follow["ok"], true,
            "Trick 2 mid-hand follow failed: {out_follow}"
        );
        let best = v_follow["best_card"].as_str().unwrap();
        assert!(
            ["5S", "7S", "JS"].contains(&best),
            "must follow spades on Trick 2: {best}"
        );

        // Late-hand reconnect (Trick 9, 5 cards left, 0 completed tricks -> 47 cards in rem_pool, triggers endgame DD!)
        let late_reconnect = r#"{
            "bot": "gm-fast",
            "mode": "play",
            "match_scores": [15, 22, 30, 8],
            "target_score": 75,
            "pass_dir": "hold",
            "objective": "playok_pairwise",
            "allow_moon_minus_26": true,
            "hand": ["4D","9D","5S","7H","QH"],
            "completed_tricks": [],
            "current_trick": {"leader": 2, "cards": ["3H","AH"]}
        }"#;
        let out_late = evaluate_json(late_reconnect);
        let v_late: serde_json::Value = serde_json::from_str(&out_late).unwrap();
        assert_eq!(
            v_late["ok"], true,
            "Late mid-hand reconnect failed: {out_late}"
        );
        let best_late = v_late["best_card"].as_str().unwrap();
        assert!(
            ["7H", "QH"].contains(&best_late),
            "must follow hearts on late reconnect: {best_late}"
        );
    }

    #[test]
    fn moon_choice_without_hand_succeeds_over_eval_endpoint() {
        // Exact payload sent by extension/background.js for IRONHEART_MOON_CHOICE (no `hand` field!)
        let req = r#"{
            "mode": "moon_choice",
            "match_scores": [23, 30, 14, 37],
            "target_score": 75,
            "objective": "winner_take_all",
            "shooter": 0
        }"#;
        let out = evaluate_json(req);
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["ok"], true, "moon_choice without hand failed: {out}");
        assert_eq!(
            v["moon_choice"], 1,
            "leading after moon (23 vs 40/56/63) should pick +26 under WTA: {out}"
        );
    }

    #[test]
    fn playok_qs_breaks_hearts_prevents_zero_world_moon_concession() {
        // Exact live replay of playok:226:12 Trick 9:
        // Q♠ fell on T7, Seat 1 legally led KH on T8 under PlayOK rules, then led JH on T9.
        // Without Q♠ breaking hearts, Seat 1 was falsely marked void in C/D/S -> 0w -> ducked 2H!
        let req = r#"{
            "bot": "gm-fast",
            "mode": "play",
            "match_scores": [36, 28, 64, 54],
            "target_score": 75,
            "pass_dir": "hold",
            "objective": "winner_take_all",
            "allow_moon_minus_26": true,
            "hand": ["QH", "3H", "2H", "5C", "4C"],
            "completed_tricks": [
                {"leader": 1, "cards": ["2C", "KC", "AC", "7C"]},
                {"leader": 3, "cards": ["AD", "7D", "QD", "8D"]},
                {"leader": 3, "cards": ["TD", "9D", "JD", "KD"]},
                {"leader": 2, "cards": ["QC", "JC", "TC", "9C"]},
                {"leader": 2, "cards": ["TS", "2S", "JS", "6S"]},
                {"leader": 0, "cards": ["3S", "KS", "9S", "AS"]},
                {"leader": 3, "cards": ["8S", "5S", "QS", "7S"]},
                {"leader": 1, "cards": ["KH", "TH", "9H", "8H"]}
            ],
            "current_trick": {"leader": 1, "cards": ["JH", "7H", "6H"]}
        }"#;
        let out = evaluate_json(req);
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["ok"], true, "playok:226:12 T9 failed: {out}");
        assert_eq!(v["hearts_broken"], true, "hearts must be broken: {out}");
        let top_reason = v["move_candidates"][0]["reason"].as_str().unwrap_or("");
        assert!(
            !top_reason.contains(", 0w)")
                && !top_reason.contains("(0w)")
                && !top_reason.contains("HeuristicFallback"),
            "must NOT collapse to 0w after Q♠ breaks hearts: {top_reason}"
        );
        let top_score = v["move_candidates"][0]["score"].as_f64().unwrap_or(0.0);
        assert!(
            top_score > 50.0,
            "expected real non-zero WTA DD EV instead of 0w EV=0.00, got {top_score}: {out}"
        );

        // Verify PlayOK allows Seat 0 to lead Hearts after Q♠ is played (before any Heart),
        // while classic rules (`allow_moon_minus_26: false`) forbid it when holding non-hearts.
        let lead_after_qs = |allow_moon: bool| {
            format!(
                r#"{{
                    "bot": "gen7",
                    "mode": "play",
                    "match_scores": [0, 0, 0, 0],
                    "target_score": 75,
                    "pass_dir": "hold",
                    "objective": "winner_take_all",
                    "allow_moon_minus_26": {allow_moon},
                    "hand": ["QH", "2H", "5C", "4C", "9D", "7D", "JS", "5S", "3S", "8H", "3H", "TC"],
                    "completed_tricks": [
                        {{"leader": 1, "cards": ["2C", "KC", "QS", "AC"]}}
                    ]
                }}"#
            )
        };
        let v_playok: serde_json::Value =
            serde_json::from_str(&evaluate_json(&lead_after_qs(true))).unwrap();
        assert_eq!(v_playok["hearts_broken"], true);
        let playok_legal: Vec<&str> = v_playok["legal_moves"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|x| x.as_str())
            .collect();
        assert!(
            playok_legal.contains(&"QH"),
            "PlayOK must allow leading Hearts after Q♠: {playok_legal:?}"
        );

        let v_classic: serde_json::Value =
            serde_json::from_str(&evaluate_json(&lead_after_qs(false))).unwrap();
        assert_eq!(v_classic["hearts_broken"], false);
        let classic_legal: Vec<&str> = v_classic["legal_moves"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|x| x.as_str())
            .collect();
        assert!(
            !classic_legal.contains(&"QH"),
            "Classic Hearts must NOT allow leading Hearts after Q♠ alone: {classic_legal:?}"
        );
    }

    #[test]
    fn eval_request_time_remaining_ms_clock_guardrails() {
        // Optional `time_remaining_ms` defaults to None and parses cleanly when provided.
        let req_with_clock = r#"{
            "bot": "gm",
            "mode": "play",
            "match_scores": [12, 18, 24, 30],
            "target_score": 75,
            "pass_dir": "hold",
            "objective": "winner_take_all",
            "allow_moon_minus_26": true,
            "time_remaining_ms": 15000,
            "hand": ["QH", "3H", "2H", "5C", "4C", "9D", "7D", "JS", "5S", "3S", "8H", "TC", "2C"],
            "completed_tricks": []
        }"#;
        let parsed: EvalRequest = serde_json::from_str(req_with_clock).unwrap();
        assert_eq!(parsed.time_remaining_ms, Some(15_000));
        let out = evaluate_json(req_with_clock);
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["ok"], true, "clock-guardrailed eval failed: {out}");
        assert!(v["best_card"].as_str().is_some());

        let req_no_clock = req_with_clock.replace(r#""time_remaining_ms": 15000,"#, "");
        let parsed_none: EvalRequest = serde_json::from_str(&req_no_clock).unwrap();
        assert_eq!(parsed_none.time_remaining_ms, None);
        let out_no_clock = evaluate_json(&req_no_clock);
        let v_no_clock: serde_json::Value = serde_json::from_str(&out_no_clock).unwrap();
        assert!(v_no_clock.get("clock_tier").is_none());
        assert!(v_no_clock.get("dd_budget_ms").is_none());
        assert_eq!(v["clock_tier"], "clock-critical");
        assert_eq!(v["dd_budget_ms"], 30);
    }

    #[test]
    fn clock_budget_build_bot_and_human_play_registry() {
        // High clock gm-ultra gets Boat-gated pure-worlds clock-high (220ms DD, keeping 5-trick DD20).
        let built_high = build_bot(
            "gm-ultra",
            MatchObjective::PlayOkSharedFirst,
            true,
            true,
            Some(300_000),
            [10, 15, 20, 5],
            75,
            7,
        );
        assert_eq!(built_high.clock_tier.as_deref(), Some("clock-high"));
        assert_eq!(built_high.dd_budget_ms, Some(220));
        assert_eq!(built_high.dd_cards_thresh, 20);

        // Negative match scores (PlayOK -26 moon) clamp safely to 0 without panic/wrap.
        let built_neg = build_bot(
            "gm-ultra",
            MatchObjective::PlayOkSharedFirst,
            true,
            true,
            Some(300_000),
            [-26, 10, 5, 0],
            75,
            13,
        );
        assert_eq!(built_neg.clock_tier.as_deref(), Some("clock-high"));
        assert_eq!(built_neg.dd_budget_ms, Some(220));
        assert_eq!(built_neg.dd_cards_thresh, 20);

        // Human play model registry isolates from loaded_models_json() and clears cleanly.
        let _guard = MODEL_REGISTRY_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        clear_loaded_models();
        assert!(!has_human_play_model());
        let play_bytes = crate::bots::nnue::tests::build_synthetic_v4_student_ihbn(
            7702,
            crate::ml::obs::ModelRules::PlayOk75Pairwise,
            64,
            32,
            64,
            64,
            32,
            32,
            false,
            true,
        );
        let res = load_human_play_model(&play_bytes).expect("valid play net bytes");
        assert!(res.contains(r#""model":"human_play""#));
        assert!(has_human_play_model());
        assert!(human_play_model().is_some());
        // loaded_models_json() keeps exact 3-field backward-compatible schema!
        assert_eq!(
            loaded_models_json(),
            r#"{"belief":false,"play":false,"pass":false}"#
        );
        let bot = production_gm("gm-ultra", MatchObjective::PlayOkSharedFirst, true, true);
        assert!(bot.opp_human_play.is_some());
        assert_eq!(bot.cfg.opp_human_blend, 0.0);
        clear_loaded_models();
        assert!(!has_human_play_model());
    }
}
