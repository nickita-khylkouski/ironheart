//! Interactive terminal workflows for IronHeart.
//!
//! Two entry points:
//! - [`run_interactive_play`]: human plays Seat 0 vs 3 bots in a local match.
//! - [`run_live_advisor`]: guides a human through a live hand on cardgames.io.

use crate::core::belief::{CompletedTrick, PlayerView};
use crate::core::card::{Card, CardSet, PassDirection};
use crate::core::game::{Bot, Deal, HandState};
use crate::core::rules::{match_winner, resolve_trick, score_hand};
use rand::rngs::SmallRng;
use rand::SeedableRng;
use std::io::{self, BufRead, Write};

// ---------------------------------------------------------------------------
// ANSI helpers
// ---------------------------------------------------------------------------

const RESET: &str = "\x1b[0m";
const BOLD: &str = "\x1b[1m";
const DIM: &str = "\x1b[2m";
const RED: &str = "\x1b[31m";
const GREEN: &str = "\x1b[32m";
const YELLOW: &str = "\x1b[33m";
const CYAN: &str = "\x1b[36m";
const MAGENTA: &str = "\x1b[1;35m";

// ---------------------------------------------------------------------------
// Small IO / parsing helpers (never panic on bad input)
// ---------------------------------------------------------------------------

/// Read one line, returning `None` on EOF.
fn read_line(reader: &mut impl BufRead) -> Option<String> {
    let mut buf = String::new();
    match reader.read_line(&mut buf) {
        Ok(0) => None,
        Ok(_) => Some(buf.trim_end_matches(['\n', '\r']).to_string()),
        Err(_) => None,
    }
}

/// Print a prompt, flush, and read one line (`None` on EOF).
fn prompt_line(reader: &mut impl BufRead, msg: &str) -> Option<String> {
    print!("{msg}");
    let _ = io::stdout().flush();
    read_line(reader)
}

/// Parse a single card token like `QS`, `ah`, `10c`, `tc`, `2C` (case-insensitive).
fn parse_card_token(token: &str) -> Option<Card> {
    Card::parse(token.trim())
}

/// Parse a whitespace-separated line into cards. `None` if any token is invalid.
fn parse_cards_line(line: &str) -> Option<Vec<Card>> {
    let mut out = Vec::new();
    for tok in line.split_whitespace() {
        match parse_card_token(tok) {
            Some(c) => out.push(c),
            None => return None,
        }
    }
    if out.is_empty() {
        return None;
    }
    Some(out)
}

/// Build a `CardSet` from a slice of cards.
fn cards_to_set(cards: &[Card]) -> CardSet {
    let mut set = CardSet::EMPTY;
    for c in cards {
        set.insert(*c);
    }
    set
}

/// Check that `cards` has no duplicates.
fn has_duplicates(cards: &[Card]) -> bool {
    for i in 0..cards.len() {
        for j in (i + 1)..cards.len() {
            if cards[i] == cards[j] {
                return true;
            }
        }
    }
    false
}

/// Seat label for display.
fn seat_label(seat: usize) -> &'static str {
    match seat {
        0 => "You",
        1 => "West",
        2 => "North",
        _ => "East",
    }
}

/// Next pass direction in the L -> R -> A -> H cycle.
fn next_pass_dir(dir: PassDirection) -> PassDirection {
    match dir {
        PassDirection::Left => PassDirection::Right,
        PassDirection::Right => PassDirection::Across,
        PassDirection::Across => PassDirection::Hold,
        PassDirection::Hold => PassDirection::Left,
    }
}

/// Parse a pass-direction answer: L / R / A / H (first char, case-insensitive).
fn parse_pass_dir_input(line: &str) -> Option<PassDirection> {
    let line = line.trim();
    if line.is_empty() {
        return None;
    }
    let first = line.chars().next()?.to_ascii_uppercase();
    match first {
        'L' => Some(PassDirection::Left),
        'R' => Some(PassDirection::Right),
        'A' => Some(PassDirection::Across),
        'H' => Some(PassDirection::Hold),
        _ => None,
    }
}

/// Parse exactly four signed `i16` scores (negative PlayOK scores allowed).
fn parse_scores_line(line: &str) -> Option<[i16; 4]> {
    let mut vals = [0i16; 4];
    let mut count = 0usize;
    for tok in line.split_whitespace() {
        if count >= 4 {
            return None;
        }
        match tok.parse::<i16>() {
            Ok(v) => {
                vals[count] = v;
                count += 1;
            }
            Err(_) => return None,
        }
    }
    if count == 4 {
        Some(vals)
    } else {
        None
    }
}

/// Colored, suit-grouped hand display (high to low within each suit).
fn grouped_hand(hand: CardSet) -> String {
    if hand.is_empty() {
        return format!("{DIM}(empty){RESET}");
    }
    hand.format_grouped(true)
}

/// Print cumulative match scores (You / West / North / East).
fn print_match_scores(scores: [i16; 4]) {
    println!(
        "  Scores: {}You={} {DIM}West={} North={} East={}{RESET}",
        BOLD, scores[0], scores[1], scores[2], scores[3]
    );
}

/// Print hearts-broken status and moon-threat warning from a view.
fn print_moon_warning(view: &PlayerView) {
    let broken = if view.hearts_broken {
        format!("{RED}BROKEN{RESET}")
    } else {
        format!("{GREEN}not broken{RESET}")
    };
    println!("  Hearts: {broken} | Hand points: {:?}", view.hand_points);
    if let Some(candidate) = view.live_moon_candidate() {
        println!(
            "  {MAGENTA}{BOLD}!! MOON THREAT !!{RESET} {MAGENTA}{} has taken {} pt(s) and nobody else has taken any — a moon shoot is still live!{RESET}",
            seat_label(candidate),
            view.hand_points[candidate]
        );
    } else if !view.is_moon_still_possible() {
        println!("  {CYAN}Moon shot is dead (2+ players have taken points).{RESET}");
    } else {
        println!("  {DIM}Moon still possible (nobody has taken points yet).{RESET}");
    }
}

/// Print ranked pass recommendations (top `limit`).
fn print_pass_evals(evals: &[crate::core::game::PassEval], limit: usize) {
    if evals.is_empty() {
        println!("  {DIM}(no pass recommendations){RESET}");
        return;
    }
    let n = evals.len().min(limit);
    println!(
        "  {CYAN}{BOLD}Advisor top {} pass(es) by {}:{RESET}",
        n,
        "EV"
    );
    for (i, ev) in evals.iter().take(n).enumerate() {
        let cards: Vec<String> = ev.cards.iter().map(|c| c.colored_str()).collect();
        println!(
            "    {BOLD}{}.{RESET} {}{RESET}  EV {}{:+.2}{RESET}  {}",
            i + 1,
            cards.join(" "),
            if i == 0 { GREEN } else { DIM },
            ev.score,
            ev.reason
        );
    }
}

/// Print ranked play recommendations (top `limit`).
fn print_move_evals(evals: &[crate::core::game::MoveEval], limit: usize) {
    if evals.is_empty() {
        println!("  {DIM}(no play recommendations){RESET}");
        return;
    }
    let n = evals.len().min(limit);
    println!(
        "  {CYAN}{BOLD}Advisor top {} play(s) by {}:{RESET}",
        n,
        "EV"
    );
    for (i, ev) in evals.iter().take(n).enumerate() {
        println!(
            "    {BOLD}{}.{RESET} {}{RESET}  EV {}{:+.2}{RESET}  {}",
            i + 1,
            ev.card.colored_str(),
            if i == 0 { GREEN } else { DIM },
            ev.score,
            ev.reason
        );
    }
}

/// Print the in-progress trick table for a `HandState`.
fn print_trick_table(state: &HandState) {
    println!(
        "  {BOLD}Trick {} / 13{RESET}  leader: {}  hearts: {}",
        state.trick_idx + 1,
        seat_label(state.trick_leader),
        if state.hearts_broken {
            format!("{RED}broken{RESET}")
        } else {
            format!("{GREEN}intact{RESET}")
        }
    );
    for seat in [1usize, 2usize, 3usize, 0usize] {
        // Find this seat's offset in the trick.
        let offset = (seat + 4 - state.trick_leader) & 3;
        let has_played = (offset as u8) < state.trick_len;
        let leader_mark = if seat == state.trick_leader { " (leader)" } else { "" };
        if has_played {
            println!(
                "    {:<5}{} : {}{RESET}",
                seat_label(seat),
                leader_mark,
                state.trick_cards[offset].colored_str()
            );
        } else {
            println!(
                "    {:<5}{} : {DIM}·{RESET}",
                seat_label(seat),
                leader_mark
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Workflow 1: local match vs bots
// ---------------------------------------------------------------------------

/// Human plays Seat 0 vs 3 bots (West=1, North=2, East=3) to `target_score`.
pub fn run_interactive_play(
    bots: [&dyn Bot; 3],
    advisor: &dyn Bot,
    target_score: u16,
    show_explain: bool,
    seed: u64,
) {
    let mut rng = SmallRng::seed_from_u64(seed);
    let stdin = io::stdin();
    let mut reader = io::BufReader::new(stdin);

    let mut match_scores = [0i16; 4];
    let mut hand_number = 1usize;

    println!(
        "{BOLD}{CYAN}=== IRONHEART: You (Seat 0) vs West / North / East ==={RESET}"
    );
    println!("First to {target_score} loses (lowest score wins). Type 'quit' to leave the match.\n");

    loop {
        let pass_dir = PassDirection::from_hand_index(hand_number - 1);
        let deal = Deal::random(&mut rng);
        let mut state = HandState::new(deal, pass_dir, match_scores, target_score);

        println!(
            "{YELLOW}{BOLD}--- Hand {hand_number} | Pass: {}{RESET}",
            pass_dir.name()
        );
        print_match_scores(match_scores);
        println!("  Hearts: {GREEN}intact{RESET} | Moon: {DIM}no points yet{RESET}\n");

        // ---- Passing phase ------------------------------------------------
        if pass_dir == PassDirection::Hold {
            println!("  {DIM}Hold hand — no passing.{RESET}\n");
        } else {
            let human_pass: [Card; 3];
            // Ask the human for a pass.
            loop {
                println!("  Your hand:");
                println!("    {}", grouped_hand(state.hands[0]));
                if let Some(line) = prompt_line(
                    &mut reader,
                    "  Enter 3 cards to pass (e.g. QS AS KS) or 'hint' / 'quit': ",
                ) {
                    let trimmed = line.trim();
                    let low = trimmed.to_ascii_lowercase();
                    if low == "quit" {
                        println!("  Quitting match.");
                        return;
                    }
                    if low == "hint" {
                        let evals = advisor.explain_pass(
                            0,
                            state.hands[0],
                            pass_dir,
                            match_scores,
                            target_score,
                        );
                        print_pass_evals(&evals, 3);
                        continue;
                    }
                    if trimmed.is_empty() {
                        println!("  Please enter 3 cards, 'hint', or 'quit'.");
                        continue;
                    }
                    match parse_cards_line(trimmed) {
                        None => {
                            println!(
                                "  {RED}Could not parse cards.{RESET} Use codes like QS, AS, KD, 10c, tc."
                            );
                            continue;
                        }
                        Some(cards) => {
                            if cards.len() != 3 {
                                println!("  You must pass exactly 3 cards (got {}).", cards.len());
                                continue;
                            }
                            if has_duplicates(&cards) {
                                println!("  Duplicate cards — pass 3 distinct cards.");
                                continue;
                            }
                            if cards.iter().any(|c| !state.hands[0].contains(*c)) {
                                println!(
                                    "  {RED}You don't hold all of those.{RESET} Your hand: {}",
                                    grouped_hand(state.hands[0])
                                );
                                continue;
                            }
                            human_pass = [cards[0], cards[1], cards[2]];
                            break;
                        }
                    }
                } else {
                    return; // EOF
                }
            }

            // Bots choose their passes, then everyone passes at once.
            let mut passes = [[Card::TWO_CLUBS; 3]; 4];
            passes[0] = human_pass;
            for seat in 1usize..4 {
                passes[seat] = bots[seat - 1].choose_pass(
                    seat,
                    state.hands[seat],
                    pass_dir,
                    match_scores,
                    target_score,
                );
            }
            state.apply_passes(passes);
            println!("  Pass complete. Your hand now:\n    {}\n", grouped_hand(state.hands[0]));
        }

        // ---- Playing phase ------------------------------------------------
        let mut quit = false;
        while !state.is_finished() && !quit {
            let current = state.current_player();
            if current == 0 {
                // Human turn.
                print_trick_table(&state);
                println!("  Your hand:\n    {}", grouped_hand(state.hands[0]));
                let view = state.view_for(0);
                print_moon_warning(&view);

                let legal = state.legal_moves_for_current();
                let legal_str: Vec<String> =
                    legal.iter().map(|c| c.colored_str()).collect();
                println!(
                    "  {GREEN}{BOLD}Legal:{RESET} {GREEN}{}{RESET}",
                    legal_str.join(" ")
                );

                if show_explain {
                    let evals = advisor.explain_play(&view);
                    print_move_evals(&evals, 3);
                }

                // Input loop for this turn.
                let chosen: Card;
                loop {
                    match prompt_line(&mut reader, "  Play a card (e.g. QS) or 'hint'/'quit': ") {
                        None => return, // EOF
                        Some(line) => {
                            let trimmed = line.trim();
                            let low = trimmed.to_ascii_lowercase();
                            if low == "quit" {
                                println!("  Quitting match.");
                                return;
                            }
                            if low == "hint" {
                                let v = state.view_for(0);
                                let evals = advisor.explain_play(&v);
                                print_move_evals(&evals, 5);
                                continue;
                            }
                            if trimmed.is_empty() {
                                println!("  Please enter a card, 'hint', or 'quit'.");
                                continue;
                            }
                            match parse_cards_line(trimmed) {
                                None => {
                                    println!(
                                        "  {RED}Could not parse '{trimmed}'.{RESET} Try QS, ah, 10c."
                                    );
                                    continue;
                                }
                                Some(cards) => {
                                    if cards.len() != 1 {
                                        println!("  Please enter a single card.");
                                        continue;
                                    }
                                    let card = cards[0];
                                    if !state.hands[0].contains(card) {
                                        println!(
                                            "  {RED}You don't have {card:?} in hand.{RESET}"
                                        );
                                        println!(
                                            "    Your hand: {}",
                                            grouped_hand(state.hands[0])
                                        );
                                        continue;
                                    }
                                    if !legal.contains(card) {
                                        println!(
                                            "  {RED}Illegal move ({card:?}).{RESET} Legal: {legal:?}"
                                        );
                                        continue;
                                    }
                                    chosen = card;
                                    break;
                                }
                            }
                        }
                    }
                }

                if let Some(trick) = state.play_card(chosen) {
                    println!(
                        "  Trick {} complete: {} takes {} pt(s).",
                        state.trick_idx,
                        seat_label(trick.winner as usize),
                        trick.points
                    );
                    let v = state.view_for(0);
                    print_moon_warning(&v);
                }
            } else {
                // Bot turn.
                let view = state.view_for(current);
                let card = bots[current - 1].choose_play(&view);
                if let Some(trick) = state.play_card(card) {
                    println!(
                        "  Trick {} complete: {} takes {} pt(s).",
                        state.trick_idx,
                        seat_label(trick.winner as usize),
                        trick.points
                    );
                    let v = state.view_for(0);
                    print_moon_warning(&v);
                }
            }
            let _ = &mut quit;
        }

        if quit {
            return;
        }

        // ---- Hand breakdown ----------------------------------------------
        let (scored, moon) = state.final_hand_scores();
        let raw = state.hand_points;
        println!("\n{BOLD}{YELLOW}=== Hand {hand_number} finished ==={RESET}");
        println!("  Raw points:  You={} West={} North={} East={}", raw[0], raw[1], raw[2], raw[3]);
        if let Some(shooter) = moon {
            println!(
                "  {MAGENTA}{BOLD}*** SHOOTING THE MOON by {}!***{RESET}",
                seat_label(shooter)
            );
            println!(
                "  Scored:      You={} West={} North={} East={}",
                scored[0], scored[1], scored[2], scored[3]
            );
        }
        for seat in 0usize..4 {
            match_scores[seat] = match_scores[seat].saturating_add(scored[seat] as i16);
        }
        println!("  Match scores now:");
        print_match_scores(match_scores);

        if let Some(winner) = match_winner(match_scores, target_score) {
            println!(
                "\n{BOLD}{GREEN}=== Match over: {} wins with {} pts! ==={RESET}",
                seat_label(winner),
                match_scores[winner]
            );
            println!("  Final: You={} West={} North={} East={}", match_scores[0], match_scores[1], match_scores[2], match_scores[3]);
            return;
        }

        hand_number += 1;
        println!("\n  Starting next hand...\n");
    }
}

// ---------------------------------------------------------------------------
// Workflow 2: live advisor for cardgames.io
// ---------------------------------------------------------------------------

/// Build the `PlayerView` for Seat 0 ("You") from live-advisor state.
fn build_live_view(
    hand: CardSet,
    initial_hand: CardSet,
    pass_dir: PassDirection,
    passed_out: CardSet,
    received: CardSet,
    played: CardSet,
    played_by: [CardSet; 4],
    void_mask: [u8; 4],
    only_penalty_trick0: [bool; 4],
    trick_idx: u8,
    trick_leader: usize,
    trick_cards: [Card; 4],
    trick_len: u8,
    hearts_broken: bool,
    hand_points: [u8; 4],
    match_scores: [i16; 4],
    target_score: u16,
    history: [CompletedTrick; 13],
    history_len: u8,
) -> PlayerView {
    let mut hand_sizes = [0u8; 4];
    hand_sizes[0] = hand.len() as u8;
    for seat in 1usize..4 {
        hand_sizes[seat] = (13usize.saturating_sub(played_by[seat].len() as usize)) as u8;
    }
    PlayerView {
        seat: 0,
        hand,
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
        match_scores,
        target_score,
        objective: crate::core::MatchObjective::WinnerTakeAll,
        allow_moon_minus_26: false,
        qs_breaks_hearts: false,
        history,
        history_len,
    }
}

/// Print unseen cards + known voids (for `status` and your-turn dashboard).
fn print_unseen_status(view: &PlayerView) {
    let unseen = view.unseen_cards();
    println!("  Unseen cards (in opponents' hands, {} total):", unseen.len());
    if unseen.is_empty() {
        println!("    {DIM}(none){RESET}");
    } else {
        println!("    {}", unseen.format_grouped(true));
    }
    if view.qs_played() {
        println!("  Queen of Spades: {DIM}already played{RESET}");
    } else if view.hand.has_qs() {
        println!("  Queen of Spades: {BOLD}in YOUR hand{RESET}");
    } else if let Some(holder) = view.known_qs_holder() {
        println!("  Queen of Spades: {MAGENTA}known with {}{RESET}", seat_label(holder));
    } else {
        println!("  Queen of Spades: {YELLOW}still out (unseen){RESET}");
    }
    // Unseen spades specifically.
    let spades_unseen = unseen.suit_len(crate::core::card::Suit::Spades);
    println!("  Unseen spades: {spades_unseen}");
    for seat in 1usize..4 {
        let mut voids: Vec<String> = Vec::new();
        for suit in crate::core::card::Suit::ALL {
            if view.is_void(seat, suit) {
                voids.push(format!("{}{}", suit.ascii_char(), suit.symbol()));
            }
        }
        if voids.is_empty() {
            println!("    {} voids: {DIM}none known{RESET}", seat_label(seat));
        } else {
            println!("    {} voids: {}", seat_label(seat), voids.join(", "));
        }
    }
    println!("  Remaining points in deck: {}", view.remaining_points_in_deck());
}

/// Guide a live hand on cardgames.io. Owns the whole session (all hands).
pub fn run_live_advisor(advisor: &dyn Bot, target_score: u16) {
    let stdin = io::stdin();
    let mut reader = io::BufReader::new(stdin);

    println!(
        "{BOLD}{CYAN}=== IRONHEART LIVE ADVISOR (cardgames.io) ==={RESET}"
    );
    println!("  Seat 0 is You; West=Left, North=Across, East=Right.");
    println!("  Commands at any card prompt: 'status' (unseen/voids), 'next' (next hand), 'quit'.\n");

    let mut match_scores = [0i16; 4];
    let mut prev_pass_dir: Option<PassDirection> = None;
    let mut first_hand = true;
    let mut hand_count = 1usize;

    loop {
        // ---- Hand setup: scores + pass direction --------------------------
        let pass_dir: PassDirection;
        if first_hand {
            // Match scores (default 0 0 0 0 on Enter).
            loop {
                match prompt_line(&mut reader, "Match scores You West North East [0 0 0 0]: ") {
                    None => return,
                    Some(line) => {
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            match_scores = [0, 0, 0, 0];
                            break;
                        }
                        if trimmed.to_ascii_lowercase() == "quit" {
                            println!("  Quitting.");
                            return;
                        }
                        match parse_scores_line(trimmed) {
                            Some(scores) => {
                                match_scores = scores;
                                break;
                            }
                            None => {
                                println!("  Please enter 4 integers, e.g. '10 5 20 0', or press Enter for 0 0 0 0.");
                                continue;
                            }
                        }
                    }
                }
            }
            // Pass direction.
            loop {
                match prompt_line(&mut reader, "Pass direction L/R/A/H (L=Left, R=Right, A=Across, H=Hold) [L]: ") {
                    None => return,
                    Some(line) => {
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            pass_dir = PassDirection::Left;
                            break;
                        }
                        if trimmed.to_ascii_lowercase() == "quit" {
                            println!("  Quitting.");
                            return;
                        }
                        match parse_pass_dir_input(trimmed) {
                            Some(d) => {
                                pass_dir = d;
                                break;
                            }
                            None => {
                                println!("  Please answer L, R, A, or H.");
                                continue;
                            }
                        }
                    }
                }
            }
        } else {
            pass_dir = next_pass_dir(prev_pass_dir.unwrap_or(PassDirection::Left));
            println!("  Next hand #{hand_count} | Pass: {}{RESET}", pass_dir.name());
            print_match_scores(match_scores);
        }
        prev_pass_dir = Some(pass_dir);

        println!(
            "{YELLOW}{BOLD}--- Live hand #{hand_count} | Pass: {}{RESET}",
            pass_dir.name()
        );
        print_match_scores(match_scores);

        // ---- Your 13 cards -------------------------------------------------
        let initial_hand: CardSet;
        loop {
            match prompt_line(
                &mut reader,
                "Your 13 cards (space-separated, e.g. 2C 5C AC 3D 7D QD 4S 9S QS 2H 6H JH AH): ",
            ) {
                None => return,
                Some(line) => {
                    let trimmed = line.trim();
                    if trimmed.to_ascii_lowercase() == "quit" {
                        println!("  Quitting.");
                        return;
                    }
                    if trimmed.is_empty() {
                        println!("  Please enter your 13 cards.");
                        continue;
                    }
                    match parse_cards_line(trimmed) {
                        None => {
                            println!("  {RED}Could not parse cards.{RESET} Use codes like 2C, QD, 10c, tc.");
                            continue;
                        }
                        Some(cards) => {
                            if cards.len() != 13 {
                                println!("  Need exactly 13 cards (got {}). Try again.", cards.len());
                                continue;
                            }
                            if has_duplicates(&cards) {
                                println!("  Duplicate cards — you can't hold the same card twice.");
                                continue;
                            }
                            initial_hand = cards_to_set(&cards);
                            break;
                        }
                    }
                }
            }
        }
        println!("  Your hand:\n    {}", grouped_hand(initial_hand));

        // ---- Mutable live state -------------------------------------------
        let mut hand = initial_hand;
        let mut passed_out = CardSet::EMPTY;
        let mut received = CardSet::EMPTY;
        let mut played = CardSet::EMPTY;
        let mut played_by = [CardSet::EMPTY; 4];
        let mut void_mask = [0u8; 4];
        let mut only_penalty_trick0 = [false; 4];
        let mut trick_idx: u8 = 0;
        let mut trick_leader: usize;
        let mut trick_cards = [Card::TWO_CLUBS; 4];
        let mut trick_len: u8 = 0;
        let mut hearts_broken = false;
        let mut hand_points = [0u8; 4];
        let mut history = [CompletedTrick::default(); 13];
        let mut history_len: u8 = 0;

        // ---- Passing --------------------------------------------------------
        if pass_dir != PassDirection::Hold {
            let evals = advisor.explain_pass(0, hand, pass_dir, match_scores, target_score);
            println!("\n  {BOLD}Pass ({}) — advisor recommendations:{RESET}", pass_dir.name());
            print_pass_evals(&evals, 5);

            // Which 3 did you pass?
            let passed_cards: [Card; 3];
            loop {
                match prompt_line(
                    &mut reader,
                    "Cards YOU passed (3, Enter = top recommendation, or 'hint'/'status'/'quit'): ",
                ) {
                    None => return,
                    Some(line) => {
                        let trimmed = line.trim();
                        let low = trimmed.to_ascii_lowercase();
                        if low == "quit" {
                            println!("  Quitting.");
                            return;
                        }
                        if low == "hint" {
                            let fresh = advisor.explain_pass(0, hand, pass_dir, match_scores, target_score);
                            print_pass_evals(&fresh, 5);
                            continue;
                        }
                        if low == "status" {
                            println!("  Your hand: {}", grouped_hand(hand));
                            continue;
                        }
                        if trimmed.is_empty() {
                            match evals.first() {
                                Some(best) => {
                                    passed_cards = best.cards;
                                    println!("  Passing (advisor #1): {}", format_pass_cards(passed_cards));
                                    break;
                                }
                                None => {
                                    println!("  No recommendation available — please type 3 cards.");
                                    continue;
                                }
                            }
                        }
                        match parse_cards_line(trimmed) {
                            None => {
                                println!("  {RED}Could not parse cards.{RESET}");
                                continue;
                            }
                            Some(cards) => {
                                if cards.len() != 3 {
                                    println!("  Pass exactly 3 cards (got {}).", cards.len());
                                    continue;
                                }
                                if has_duplicates(&cards) {
                                    println!("  Duplicate cards.");
                                    continue;
                                }
                                if cards.iter().any(|c| !hand.contains(*c)) {
                                    println!("  {RED}You don't hold all of those.{RESET} Hand: {}", grouped_hand(hand));
                                    continue;
                                }
                                passed_cards = [cards[0], cards[1], cards[2]];
                                break;
                            }
                        }
                    }
                }
            }
            passed_out = cards_to_set(&passed_cards);
            hand = hand.difference(passed_out);
            println!("  Passed out: {}", format_pass_cards(passed_cards));

            // Which 3 did you receive?
            let received_cards: [Card; 3];
            loop {
                match prompt_line(
                    &mut reader,
                    "Cards you RECEIVED (3, space-separated, or 'status'/'quit'): ",
                ) {
                    None => return,
                    Some(line) => {
                        let trimmed = line.trim();
                        let low = trimmed.to_ascii_lowercase();
                        if low == "quit" {
                            println!("  Quitting.");
                            return;
                        }
                        if low == "status" {
                            println!("  Your hand (before received): {}", grouped_hand(hand));
                            println!("  Passed out: {}", format_pass_cards(passed_cards));
                            continue;
                        }
                        if trimmed.is_empty() {
                            println!("  Please enter the 3 cards you received.");
                            continue;
                        }
                        match parse_cards_line(trimmed) {
                            None => {
                                println!("  {RED}Could not parse cards.{RESET}");
                                continue;
                            }
                            Some(cards) => {
                                if cards.len() != 3 {
                                    println!("  Need exactly 3 cards (got {}).", cards.len());
                                    continue;
                                }
                                if has_duplicates(&cards) {
                                    println!("  Duplicate cards.");
                                    continue;
                                }
                                if cards.iter().any(|c| hand.contains(*c)) {
                                    println!("  {RED}One of those is already in your remaining hand.{RESET}");
                                    continue;
                                }
                                if cards.iter().any(|c| passed_out.contains(*c)) {
                                    println!("  {RED}You can't receive back a card you just passed.{RESET}");
                                    continue;
                                }
                                received_cards = [cards[0], cards[1], cards[2]];
                                break;
                            }
                        }
                    }
                }
            }
            received = cards_to_set(&received_cards);
            hand = hand.union(received);
            println!("  Your hand after the pass:\n    {}", grouped_hand(hand));
        } else {
            println!("  {DIM}Hold hand — no pass.{RESET}");
        }

        // ---- Who leads Trick 1? --------------------------------------------
        if hand.contains(Card::TWO_CLUBS) {
            trick_leader = 0;
            println!("{GREEN}You hold 2C — you lead Trick 1.{RESET}");
        } else {
            println!("  You don't hold 2C — who leads Trick 1? (2C is out)");
            loop {
                match prompt_line(&mut reader, "Leader seat W/N/E (West/North/East): ") {
                    None => return,
                    Some(line) => {
                        let trimmed = line.trim();
                        if trimmed.to_ascii_lowercase() == "quit" {
                            println!("  Quitting.");
                            return;
                        }
                        let first = trimmed.chars().next().map(|c| c.to_ascii_uppercase());
                        match first {
                            Some('W') | Some('1') => {
                                trick_leader = 1;
                                break;
                            }
                            Some('N') | Some('2') => {
                                trick_leader = 2;
                                break;
                            }
                            Some('E') | Some('3') => {
                                trick_leader = 3;
                                break;
                            }
                            _ => {
                                println!("  Please answer W, N, or E.");
                                continue;
                            }
                        }
                    }
                }
            }
            println!("  Trick 1 leader: {}", seat_label(trick_leader));
        }

        // ---- Trick-by-trick --------------------------------------------------
        let mut move_to_next_hand = false;
        let mut abandoned = false;

        while trick_idx < 13 && !move_to_next_hand {
            println!(
                "\n{CYAN}{BOLD}=== Trick {} / 13 (leader: {}) ==={RESET}",
                trick_idx + 1,
                seat_label(trick_leader)
            );
            // Current trick so far.
            if trick_len == 0 {
                println!("  (trick empty — leader to play)");
            } else {
                for offset in 0..(trick_len as usize) {
                    let seat = (trick_leader + offset) & 3;
                    println!("    {}: {}", seat_label(seat), trick_cards[offset].colored_str());
                }
            }

            for offset in 0usize..4 {
                if move_to_next_hand {
                    break;
                }
                let seat = (trick_leader + offset) & 3;
                if seat == 0 {
                    // ---- Your turn -----------------------------------------
                    let view = build_live_view(
                        hand,
                        initial_hand,
                        pass_dir,
                        passed_out,
                        received,
                        played,
                        played_by,
                        void_mask,
                        only_penalty_trick0,
                        trick_idx,
                        trick_leader,
                        trick_cards,
                        trick_len,
                        hearts_broken,
                        hand_points,
                        match_scores,
                        target_score,
                        history,
                        history_len,
                    );
                    // Tactical dashboard.
                    println!("  {BOLD}--- Your turn ---{RESET}");
                    println!("  Your hand:\n    {}", grouped_hand(hand));
                    print_unseen_status(&view);
                    print_moon_warning(&view);
                    let legal = view.legal_moves();
                    let legal_str: Vec<String> = legal.iter().map(|c| c.colored_str()).collect();
                    println!(
                        "  {GREEN}{BOLD}Legal:{RESET} {GREEN}{}{RESET}",
                        legal_str.join(" ")
                    );
                    let evals = advisor.explain_play(&view);
                    print_move_evals(&evals, 5);

                    let mut chosen: Option<Card> = None;
                    loop {
                        match prompt_line(
                            &mut reader,
                            "  Card you played (Enter = #1 recommendation, or 'hint'/'status'/'next'/'quit'): ",
                        ) {
                            None => return,
                            Some(line) => {
                                let trimmed = line.trim();
                                let low = trimmed.to_ascii_lowercase();
                                if low == "quit" {
                                    println!("  Quitting.");
                                    return;
                                }
                                if low == "next" {
                                    move_to_next_hand = true;
                                    abandoned = trick_idx < 13;
                                    break;
                                }
                                if low == "hint" {
                                    let v = build_live_view(
                                        hand,
                                        initial_hand,
                                        pass_dir,
                                        passed_out,
                                        received,
                                        played,
                                        played_by,
                                        void_mask,
                                        only_penalty_trick0,
                                        trick_idx,
                                        trick_leader,
                                        trick_cards,
                                        trick_len,
                                        hearts_broken,
                                        hand_points,
                                        match_scores,
                                        target_score,
                                        history,
                                        history_len,
                                    );
                                    let fresh = advisor.explain_play(&v);
                                    print_move_evals(&fresh, 5);
                                    continue;
                                }
                                if low == "status" {
                                    let v = build_live_view(
                                        hand,
                                        initial_hand,
                                        pass_dir,
                                        passed_out,
                                        received,
                                        played,
                                        played_by,
                                        void_mask,
                                        only_penalty_trick0,
                                        trick_idx,
                                        trick_leader,
                                        trick_cards,
                                        trick_len,
                                        hearts_broken,
                                        hand_points,
                                        match_scores,
                                        target_score,
                                        history,
                                        history_len,
                                    );
                                    print_unseen_status(&v);
                                    println!("  Your hand: {}", grouped_hand(hand));
                                    let ls: Vec<String> =
                                        v.legal_moves().iter().map(|c| c.colored_str()).collect();
                                    println!("  {GREEN}Legal:{RESET} {GREEN}{}{RESET}", ls.join(" "));
                                    continue;
                                }
                                if trimmed.is_empty() {
                                    match evals.first() {
                                        Some(best) => {
                                            let card = best.card;
                                            if !hand.contains(card) || !legal.contains(card) {
                                                println!("  {RED}Recommendation {card:?} is no longer legal.{RESET} Please type a card.");
                                                continue;
                                            }
                                            println!("  Playing (advisor #1): {}", card.colored_str());
                                            chosen = Some(card);
                                            break;
                                        }
                                        None => {
                                            println!("  No recommendation available — please type a card.");
                                            continue;
                                        }
                                    }
                                }
                                match parse_cards_line(trimmed) {
                                    None => {
                                        println!("  {RED}Could not parse '{trimmed}'.{RESET} Try QS, ah, 10c.");
                                        continue;
                                    }
                                    Some(cards) => {
                                        if cards.len() != 1 {
                                            println!("  Please enter a single card.");
                                            continue;
                                        }
                                        let card = cards[0];
                                        if !hand.contains(card) {
                                            println!("  {RED}You don't have {card:?} in your remaining hand.{RESET}");
                                            println!("    Your hand: {}", grouped_hand(hand));
                                            continue;
                                        }
                                        if !legal.contains(card) {
                                            println!("  {RED}Illegal move ({card:?}).{RESET} Legal: {legal:?}");
                                            continue;
                                        }
                                        chosen = Some(card);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    let Some(chosen) = chosen else {
                        break;
                    };

                    // Apply your play.
                    let lead_suit = if trick_len > 0 {
                        Some(trick_cards[0].suit())
                    } else {
                        None
                    };
                    if let Some(ls) = lead_suit {
                        if chosen.suit() != ls {
                            void_mask[0] |= 1u8 << (ls as u8);
                            if trick_idx == 0 && chosen.is_penalty() {
                                only_penalty_trick0[0] = true;
                            }
                        }
                    }
                    if chosen.is_heart() {
                        hearts_broken = true;
                    }
                    hand.remove(chosen);
                    played.insert(chosen);
                    played_by[0].insert(chosen);
                    trick_cards[trick_len as usize] = chosen;
                    trick_len += 1;
                    println!("  You played: {}", chosen.colored_str());
                } else {
                    // ---- Opponent's turn ------------------------------------
                    println!("  {BOLD}--- {} to play ---{RESET}", seat_label(seat));
                    let mut played_card: Option<Card> = None;
                    loop {
                        match prompt_line(
                            &mut reader,
                            &format!("    Card {} played (or 'status'/'next'/'quit'): ", seat_label(seat)),
                        ) {
                            None => return,
                            Some(line) => {
                                let trimmed = line.trim();
                                let low = trimmed.to_ascii_lowercase();
                                if low == "quit" {
                                    println!("  Quitting.");
                                    return;
                                }
                                if low == "next" {
                                    move_to_next_hand = true;
                                    abandoned = trick_idx < 13;
                                    break;
                                }
                                if low == "status" {
                                    let v = build_live_view(
                                        hand,
                                        initial_hand,
                                        pass_dir,
                                        passed_out,
                                        received,
                                        played,
                                        played_by,
                                        void_mask,
                                        only_penalty_trick0,
                                        trick_idx,
                                        trick_leader,
                                        trick_cards,
                                        trick_len,
                                        hearts_broken,
                                        hand_points,
                                        match_scores,
                                        target_score,
                                        history,
                                        history_len,
                                    );
                                    print_unseen_status(&v);
                                    println!("  Your hand: {}", grouped_hand(hand));
                                    continue;
                                }
                                if low == "hint" {
                                    println!("  Hint is only for your own turn — enter the card or 'status'.");
                                    continue;
                                }
                                if trimmed.is_empty() {
                                    println!("  Please enter the card {} played.", seat_label(seat));
                                    continue;
                                }
                                match parse_cards_line(trimmed) {
                                    None => {
                                        println!("  {RED}Could not parse '{trimmed}'.{RESET} Try QS, ah, 10c.");
                                        continue;
                                    }
                                    Some(cards) => {
                                        if cards.len() != 1 {
                                            println!("  Please enter a single card.");
                                            continue;
                                        }
                                        let card = cards[0];
                                        if played.contains(card) {
                                            println!("  {RED}{card:?} has already been played.{RESET}");
                                            continue;
                                        }
                                        if hand.contains(card) {
                                            println!("  {RED}{card:?} is in YOUR hand — opponents can't play it.{RESET}");
                                            continue;
                                        }
                                        played_card = Some(card);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    let Some(played_card) = played_card else {
                        break;
                    };

                    let lead_suit = if trick_len > 0 {
                        Some(trick_cards[0].suit())
                    } else {
                        None
                    };
                    if let Some(ls) = lead_suit {
                        if played_card.suit() != ls {
                            void_mask[seat] |= 1u8 << (ls as u8);
                            if trick_idx == 0 && played_card.is_penalty() {
                                only_penalty_trick0[seat] = true;
                            }
                        }
                    }
                    if played_card.is_heart() {
                        hearts_broken = true;
                    }
                    played.insert(played_card);
                    played_by[seat].insert(played_card);
                    trick_cards[trick_len as usize] = played_card;
                    trick_len += 1;
                    println!("    {} played: {}", seat_label(seat), played_card.colored_str());
                }

                // Trick complete?
                if trick_len == 4 {
                    let (winner, pts) = resolve_trick(trick_leader, trick_cards);
                    hand_points[winner] += pts;
                    let completed = CompletedTrick {
                        leader: trick_leader as u8,
                        winner: winner as u8,
                        points: pts,
                        cards: trick_cards,
                    };
                    history[history_len as usize] = completed;
                    history_len += 1;
                    let finished_trick = trick_idx + 1;
                    println!(
                        "  {YELLOW}Trick {finished_trick}/13 → {} takes {} pt(s).{RESET}",
                        seat_label(winner),
                        pts
                    );
                    trick_idx += 1;
                    trick_leader = winner;
                    trick_len = 0;
                    if trick_idx >= 13 {
                        break;
                    }
                }
            }
        }

        // ---- Hand end --------------------------------------------------------
        if abandoned || move_to_next_hand {
            // Score whatever points were taken so far in this (incomplete) hand.
            let (scored, moon) = score_hand(hand_points);
            println!("\n  {YELLOW}Hand abandoned early — scoring points taken so far:{RESET}");
            println!("  Raw so far: You={} West={} North={} East={}", hand_points[0], hand_points[1], hand_points[2], hand_points[3]);
            if let Some(shooter) = moon {
                println!("  {MAGENTA}{BOLD}*** MOON by {} ***{RESET}", seat_label(shooter));
            }
            for seat in 0usize..4 {
                match_scores[seat] = match_scores[seat].saturating_add(scored[seat] as i16);
            }
            print_match_scores(match_scores);
            if let Some(winner) = match_winner(match_scores, target_score) {
                println!(
                    "\n{BOLD}{GREEN}=== Match over: {} wins with {} pts! ==={RESET}",
                    seat_label(winner),
                    match_scores[winner]
                );
                return;
            }
            first_hand = false;
            hand_count += 1;
            continue;
        }

        let (scored, moon) = score_hand(hand_points);
        let raw = hand_points;
        println!("\n{BOLD}{YELLOW}=== Live hand #{hand_count} finished ==={RESET}");
        println!("  Raw points:  You={} West={} North={} East={}", raw[0], raw[1], raw[2], raw[3]);
        if let Some(shooter) = moon {
            println!(
                "  {MAGENTA}{BOLD}*** SHOOTING THE MOON by {}!***{RESET}",
                seat_label(shooter)
            );
            println!(
                "  Scored:      You={} West={} North={} East={}",
                scored[0], scored[1], scored[2], scored[3]
            );
        }
        for seat in 0usize..4 {
            match_scores[seat] = match_scores[seat].saturating_add(scored[seat] as i16);
        }
        println!("  Match scores now:");
        print_match_scores(match_scores);

        if let Some(winner) = match_winner(match_scores, target_score) {
            println!(
                "\n{BOLD}{GREEN}=== Match over: {} wins with {} pts! ==={RESET}",
                seat_label(winner),
                match_scores[winner]
            );
            println!("  Final: You={} West={} North={} East={}", match_scores[0], match_scores[1], match_scores[2], match_scores[3]);
            return;
        }

        // Next-hand prompt.
        println!("  Type 'next' for the next hand, 'status' to reprint unseen/voids, or 'quit' to exit.");
        loop {
            match prompt_line(&mut reader, "Next? ") {
                None => return,
                Some(line) => {
                    let low = line.trim().to_ascii_lowercase();
                    if low == "quit" {
                        println!("  Quitting.");
                        return;
                    }
                    if low == "next" || low.is_empty() {
                        first_hand = false;
                        hand_count += 1;
                        break;
                    }
                    if low == "status" {
                        let v = build_live_view(
                            hand,
                            initial_hand,
                            pass_dir,
                            passed_out,
                            received,
                            played,
                            played_by,
                            void_mask,
                            only_penalty_trick0,
                            trick_idx,
                            trick_leader,
                            trick_cards,
                            trick_len,
                            hearts_broken,
                            hand_points,
                            match_scores,
                            target_score,
                            history,
                            history_len,
                        );
                        print_unseen_status(&v);
                        print_moon_warning(&v);
                        println!("  Your hand: {}", grouped_hand(hand));
                        continue;
                    }
                    println!("  Please type 'next', 'status', or 'quit'.");
                }
            }
        }
    }
}

/// Format a 3-card pass for display.
fn format_pass_cards(cards: [Card; 3]) -> String {
    cards.iter().map(|c| c.colored_str()).collect::<Vec<_>>().join(" ")
}
