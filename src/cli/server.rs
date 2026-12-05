use crate::api::{
    evaluate_json, has_human_play_model, has_root_transformer_model, load_belief_model,
    load_human_play_model, load_pass_model, load_play_model, load_root_transformer_model,
    loaded_models, loaded_models_json,
};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Env vars (override) and default paths for the optional neural `.ihbn`
/// models auto-loaded by [`run_local_server`]. Drop trained files at the
/// default paths (relative to the server's working directory) and they are
/// picked up on the next start — no rebuild required.
const BELIEF_ENV: &str = "IRONHEART_BELIEF_MODEL";
const PLAY_ENV: &str = "IRONHEART_PLAY_MODEL";
const PASS_ENV: &str = "IRONHEART_PASS_MODEL";
const ROOT_TRANSFORMER_ENV: &str = "IRONHEART_ROOT_TRANSFORMER_MODEL";
const HUMAN_PLAY_ENV: &str = "IRONHEART_HUMAN_PLAY_MODEL";
const BELIEF_DEFAULT: &str = "models/belief.ihbn";
const PLAY_DEFAULT: &str = "models/play.ihbn";
const PASS_DEFAULT: &str = "models/pass.ihbn";
const ROOT_TRANSFORMER_DEFAULT: &str = "models/teacher_v4.ihbn";
const HUMAN_PLAY_DEFAULT: &str = "models/human_play.ihbn";

/// Directory for server-side telemetry JSONL files (`live_hands.jsonl`,
/// `live_evals.jsonl`). Override via `IRONHEART_LOG_DIR`.
const LOG_DIR_ENV: &str = "IRONHEART_LOG_DIR";
const LOG_DIR_DEFAULT: &str = "ml/data";

static LOGGED_HANDS: AtomicU64 = AtomicU64::new(0);
static LOG_WRITE_LOCK: Mutex<()> = Mutex::new(());

fn resolve_log_dir() -> PathBuf {
    match std::env::var(LOG_DIR_ENV) {
        Ok(p) if !p.trim().is_empty() => PathBuf::from(p.trim()),
        _ => PathBuf::from(LOG_DIR_DEFAULT),
    }
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn append_jsonl_line(dir: &Path, filename: &str, line: &str) -> std::io::Result<()> {
    let _guard = LOG_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::fs::create_dir_all(dir)?;
    let path = dir.join(filename);
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    let mut buf = Vec::with_capacity(line.len() + 1);
    buf.extend_from_slice(line.as_bytes());
    buf.push(b'\n');
    f.write_all(&buf)?;
    Ok(())
}

fn write_log_hand(dir: &Path, raw_body: &str) -> std::io::Result<u64> {
    let sanitized = raw_body.replace(['\r', '\n'], " ");
    append_jsonl_line(dir, "live_hands.jsonl", sanitized.trim())?;
    let count = LOGGED_HANDS.fetch_add(1, Ordering::Relaxed) + 1;
    Ok(count)
}

// Fingerprint the actual executable once, including uncommitted builds.
fn native_build() -> &'static str {
    static BUILD: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    BUILD.get_or_init(|| std::env::current_exe().and_then(std::fs::read)
        .map(|bytes| format!("native-crc32-{:08x}", crate::ml::crc32_ieee(&bytes)))
        .unwrap_or_else(|_| "native-unknown".to_owned()))
}

fn format_eval_trace_line(req_json: &str, resp_json: &str, latency_ms: u64) -> String {
    let req_val: serde_json::Value =
        serde_json::from_str(req_json).unwrap_or(serde_json::Value::Null);
    let resp_val: serde_json::Value =
        serde_json::from_str(resp_json).unwrap_or(serde_json::Value::Null);

    let req_summary = serde_json::json!({
        "mode": req_val.get("mode").cloned().unwrap_or(serde_json::Value::Null),
        "bot": req_val.get("bot").cloned().unwrap_or(serde_json::Value::Null),
        "pass_dir": req_val.get("pass_dir").cloned().unwrap_or(serde_json::Value::Null),
        "objective": req_val.get("objective").cloned().unwrap_or(serde_json::Value::Null),
        "target_score": req_val.get("target_score").cloned().unwrap_or(serde_json::Value::Null),
        "match_scores": req_val.get("match_scores").cloned().unwrap_or(serde_json::Value::Null),
        "hand_len": req_val.get("hand").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0),
        "completed_tricks": req_val.get("completed_tricks").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0),
        "current_trick_len": req_val
            .get("current_trick")
            .and_then(|ct| ct.get("cards"))
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0),
    });

    let top_score = resp_val
        .get("move_candidates")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .and_then(|c| c.get("score"))
        .or_else(|| {
            resp_val
                .get("pass_candidates")
                .and_then(|v| v.as_array())
                .and_then(|a| a.first())
                .and_then(|c| c.get("score"))
        })
        .cloned()
        .unwrap_or(serde_json::Value::Null);

    let second_score = resp_val
        .get("move_candidates")
        .and_then(|v| v.as_array())
        .and_then(|a| a.get(1))
        .and_then(|c| c.get("score"))
        .or_else(|| {
            resp_val
                .get("pass_candidates")
                .and_then(|v| v.as_array())
                .and_then(|a| a.get(1))
                .and_then(|c| c.get("score"))
        })
        .cloned()
        .unwrap_or(serde_json::Value::Null);

    let resp_summary = serde_json::json!({
        "ok": resp_val.get("ok").cloned().unwrap_or(serde_json::Value::Bool(false)),
        "error": resp_val.get("error").cloned().unwrap_or(serde_json::Value::Null),
        "bot": resp_val.get("bot").cloned().unwrap_or(serde_json::Value::Null),
        "best_card": resp_val.get("best_card").cloned().unwrap_or(serde_json::Value::Null),
        "best_pass": resp_val.get("best_pass").cloned().unwrap_or(serde_json::Value::Null),
        "pass_dir_fallback": resp_val.get("pass_dir_fallback").cloned().unwrap_or(serde_json::Value::Null),
        "is_endgame_dd": resp_val.get("is_endgame_dd").cloned().unwrap_or(serde_json::Value::Null),
        "top_score": top_score,
        "second_score": second_score,
        "legal_moves_len": resp_val.get("legal_moves").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0),
        "moon_choice": resp_val.get("moon_choice").cloned().unwrap_or(serde_json::Value::Null),
    });

    let models_val: serde_json::Value =
        serde_json::from_str(&loaded_models_json()).unwrap_or(serde_json::Value::Null);

    serde_json::json!({
        "request_id": req_val.get("request_id"),
        "hand_record_id": req_val.get("hand_record_id"),
        "engine_build": native_build(),
        "ts_ms": now_unix_ms(),
        "latency_ms": latency_ms,
        "models": models_val,
        "request": req_summary,
        "response": resp_summary,
    })
    .to_string()
}

fn append_eval_trace(dir: &Path, req_json: &str, resp_json: &str, latency_ms: u64) {
    let line = format_eval_trace_line(req_json, resp_json, latency_ms);
    if let Err(e) = append_jsonl_line(dir, "live_evals.jsonl", &line) {
        eprintln!(
            "  WARNING: failed to append eval trace to {}/live_evals.jsonl: {}",
            dir.display(),
            e
        );
    }
}

/// Resolve one model's path: explicit env var if set (even if the file is
/// missing, so a typo is reported), else the default path if it exists.
fn resolve_model_path(env_var: &str, default: &str) -> Option<PathBuf> {
    match std::env::var(env_var) {
        Ok(p) if !p.trim().is_empty() => Some(PathBuf::from(p)),
        _ if Path::new(default).exists() => Some(PathBuf::from(default)),
        _ => None,
    }
}

/// Attempt to load one neural model file into the shared `crate::api`
/// registry. Missing/unreadable/invalid files are reported and skipped so
/// the server still starts with the heuristic/PIMC engine.
fn try_load_model(kind: &str, path: &Path, load: fn(&[u8]) -> Result<String, String>) {
    match std::fs::read(path) {
        Ok(bytes) => match load(&bytes) {
            Ok(_) => println!("  neural {} model loaded: {}", kind, path.display()),
            Err(e) => eprintln!(
                "  WARNING: failed to load neural {} model {}: {} (running without it)",
                kind,
                path.display(),
                e
            ),
        },
        Err(e) => eprintln!(
            "  WARNING: could not read neural {} model {}: {} (running without it)",
            kind,
            path.display(),
            e
        ),
    }
}

/// Auto-load neural `.ihbn` models from the env vars / default `models/`
/// paths described above. Safe to call when no models are present: it is a
/// no-op and the server behaves exactly as before.
fn auto_load_neural_models() {
    if let Some(p) = resolve_model_path(BELIEF_ENV, BELIEF_DEFAULT) {
        try_load_model("belief", &p, load_belief_model);
    }
    if let Some(p) = resolve_model_path(PLAY_ENV, PLAY_DEFAULT) {
        try_load_model("play", &p, load_play_model);
    }
    if let Some(p) = resolve_model_path(PASS_ENV, PASS_DEFAULT) {
        try_load_model("pass", &p, load_pass_model);
    }
    if let Some(p) = resolve_model_path(ROOT_TRANSFORMER_ENV, ROOT_TRANSFORMER_DEFAULT) {
        try_load_model("root_transformer", &p, load_root_transformer_model);
    }
    if let Some(p) = resolve_model_path(HUMAN_PLAY_ENV, HUMAN_PLAY_DEFAULT) {
        try_load_model("human_play", &p, load_human_play_model);
    }
}

/// Body of `GET /health`. All pre-existing fields are preserved verbatim;
/// `models` reports which neural `.ihbn` models are currently loaded
/// (`belief`, `play`, `pass`, `root_transformer`, `human_play`), alongside
/// `version` and `logged_hands` telemetry.
fn health_json() -> String {
    let m = loaded_models();
    let root_transformer = has_root_transformer_model();
    let human_play = has_human_play_model();
    format!(
        "{{\"ok\":true,\"engine\":\"ironheart-v4\",\"mode\":\"native-multicore\",\"version\":\"{}\",\"logged_hands\":{},\"models\":{{\"belief\":{},\"play\":{},\"pass\":{},\"root_transformer\":{},\"human_play\":{}}}}}",
        env!("CARGO_PKG_VERSION"),
        LOGGED_HANDS.load(Ordering::Relaxed),
        m.belief,
        m.play,
        m.pass,
        root_transformer,
        human_play
    )
}

/// Start a lightweight, zero-dependency local HTTP JSON server for multi-core native `gm-ultra`.
/// Uses Rayon's persistent worker pool so each worker retains its warm 4 MB exact-DD transposition
/// table across consecutive tricks instead of allocating/destroying it per HTTP request.
pub fn run_local_server(port: u16) {
    // Hot-load trained neural models (env vars / models/*.ihbn) before
    // serving, so every `GrandmasterBot` built by `crate::api` uses them.
    native_build();
    auto_load_neural_models();
    let log_dir = resolve_log_dir();
    let addr = format!("127.0.0.1:{}", port);
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        panic!("Failed to bind IronHeart local server on {}: {}", addr, e);
    });
    println!(
        "IronHeart v5 Local Native Server listening on http://{}",
        addr
    );
    println!("  GET  /health  -> status check (includes loaded neural models & log counts)");
    println!("  POST /eval    -> evaluate Hearts hand/pass JSON (persistent TT pool)");
    println!("  POST /log     -> append completed live hand JSONL ({}/live_hands.jsonl)", log_dir.display());
    println!("Press Ctrl+C to stop.");

    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                // Never run blocking TCP socket I/O on the global Rayon compute pool:
                // idle Chrome preconnects would occupy Rayon workers and deadlock `par_iter()`.
                let spawn_res = std::thread::Builder::new()
                    .name("http-worker".to_string())
                    .spawn(move || {
                        if let Err(err) =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                handle_client(stream);
                            }))
                        {
                            let msg = if let Some(s) = err.downcast_ref::<&str>() {
                                *s
                            } else if let Some(s) = err.downcast_ref::<String>() {
                                s.as_str()
                            } else {
                                "unknown panic"
                            };
                            eprintln!("  ERROR: caught panic in HTTP worker: {}", msg);
                        }
                    });
                if let Err(e) = spawn_res {
                    eprintln!("  ERROR: failed to spawn HTTP worker thread: {}", e);
                }
            }
            Err(e) => eprintln!("Accept error: {}", e),
        }
    }
}

fn write_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let header = format!(
        "HTTP/1.1 {}\r\n\
         Content-Type: {}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type\r\n\
         Connection: close\r\n\r\n",
        status,
        content_type,
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn handle_client(mut stream: TcpStream) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_nodelay(true);
    let mut reader = match stream.try_clone() {
        Ok(s) => BufReader::new(s),
        Err(_) => return,
    };

    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    let path = parts[1];

    let mut content_length: usize = 0;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    if method == "OPTIONS" {
        write_response(&mut stream, "204 No Content", "text/plain", "");
        return;
    }

    if method == "GET" && (path == "/health" || path == "/") {
        let body = health_json();
        write_response(&mut stream, "200 OK", "application/json", &body);
        return;
    }

    if method == "POST" && path == "/eval" {
        if content_length > 256 * 1024 {
            write_response(
                &mut stream,
                "413 Payload Too Large",
                "application/json",
                r#"{"ok":false,"error":"Payload too large"}"#,
            );
            return;
        }
        let mut buf = vec![0u8; content_length];
        if reader.read_exact(&mut buf).is_err() {
            write_response(
                &mut stream,
                "400 Bad Request",
                "application/json",
                r#"{"ok":false,"error":"Failed to read request body"}"#,
            );
            return;
        }
        let body_str = String::from_utf8_lossy(&buf);
        let t0 = Instant::now();
        let mut response: serde_json::Value = serde_json::from_str(&evaluate_json(&body_str))
            .expect("engine serializes a JSON response");
        response["engine_build"] = native_build().into();
        let resp_json = response.to_string();
        let latency_ms = t0.elapsed().as_millis() as u64;
        write_response(&mut stream, "200 OK", "application/json", &resp_json);
        let log_dir = resolve_log_dir();
        append_eval_trace(&log_dir, &body_str, &resp_json, latency_ms);
        return;
    }

    if method == "POST" && path == "/log" {
        if content_length > 1024 * 1024 {
            write_response(
                &mut stream,
                "413 Payload Too Large",
                "application/json",
                r#"{"ok":false,"error":"Payload too large"}"#,
            );
            return;
        }
        let mut buf = vec![0u8; content_length];
        if reader.read_exact(&mut buf).is_err() {
            write_response(
                &mut stream,
                "400 Bad Request",
                "application/json",
                r#"{"ok":false,"error":"Failed to read log body"}"#,
            );
            return;
        }
        let body_str = String::from_utf8_lossy(&buf);
        let log_dir = resolve_log_dir();
        match write_log_hand(&log_dir, &body_str) {
            Ok(logged_hands) => {
                let body = format!("{{\"ok\":true,\"logged_hands\":{}}}", logged_hands);
                write_response(&mut stream, "200 OK", "application/json", &body);
            }
            Err(e) => {
                let err_json = serde_json::json!({
                    "ok": false,
                    "error": format!("Failed to write live hand log: {}", e),
                })
                .to_string();
                write_response(
                    &mut stream,
                    "500 Internal Server Error",
                    "application/json",
                    &err_json,
                );
            }
        }
        return;
    }

    write_response(
        &mut stream,
        "404 Not Found",
        "application/json",
        r#"{"ok":false,"error":"Not found"}"#,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn health_json_preserves_existing_fields_and_adds_models() {
        let body = health_json();
        let v: serde_json::Value = serde_json::from_str(&body).expect("health must be JSON");
        assert_eq!(v["ok"], true);
        assert_eq!(v["engine"], "ironheart-v4");
        assert_eq!(v["mode"], "native-multicore");
        assert_eq!(v["version"], env!("CARGO_PKG_VERSION"));
        assert!(
            v["logged_hands"].is_u64(),
            "health must include logged_hands u64: {body}"
        );
        assert!(
            v["models"].is_object(),
            "health must include models: {body}"
        );
        for kind in ["belief", "play", "pass", "root_transformer", "human_play"] {
            assert!(
                v["models"][kind].is_boolean(),
                "models.{kind} must be bool: {body}"
            );
        }
        assert_eq!(ROOT_TRANSFORMER_ENV, "IRONHEART_ROOT_TRANSFORMER_MODEL");
        assert_eq!(ROOT_TRANSFORMER_DEFAULT, "models/teacher_v4.ihbn");
        assert_eq!(HUMAN_PLAY_ENV, "IRONHEART_HUMAN_PLAY_MODEL");
        assert_eq!(HUMAN_PLAY_DEFAULT, "models/human_play.ihbn");
    }

    #[test]
    fn log_hand_writes_jsonl_and_reports_errors() {
        let unique = format!(
            "ironheart_server_test_{}_{}",
            std::process::id(),
            now_unix_ms()
        );
        let dir = std::env::temp_dir().join(unique);
        let before = LOGGED_HANDS.load(Ordering::Relaxed);
        let after = write_log_hand(&dir, "{\"id\":\"playok:1:1\",\"tricks\":13}\n")
            .expect("write_log_hand must succeed in temp dir");
        assert!(after > before);

        let content = std::fs::read_to_string(dir.join("live_hands.jsonl"))
            .expect("live_hands.jsonl must exist");
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 1);
        let parsed: serde_json::Value =
            serde_json::from_str(lines[0]).expect("logged line must be valid JSON");
        assert_eq!(parsed["id"], "playok:1:1");

        // Writing under a path that is a regular file must fail (not silently succeed).
        let blocking_file = dir.join("live_hands.jsonl");
        assert!(write_log_hand(&blocking_file, "{\"id\":\"bad\"}").is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn eval_trace_formats_and_appends_jsonl() {
        let unique = format!(
            "ironheart_eval_trace_test_{}_{}",
            std::process::id(),
            now_unix_ms()
        );
        let dir = std::env::temp_dir().join(unique);
        let req = r#"{"request_id":"test-request","hand_record_id":"test-hand","bot":"gen7","mode":"pass","pass_dir":"hold","match_scores":[0,0,0,0],"target_score":75,"hand":["2C","3C","4C","5C","6C","7C","8C","9C","TC","JC","QC","KC","AC"]}"#;
        let resp = evaluate_json(req);
        append_eval_trace(&dir, req, &resp, 42);

        let content = std::fs::read_to_string(dir.join("live_evals.jsonl"))
            .expect("live_evals.jsonl must exist");
        let line = content.lines().next().expect("one trace line");
        let v: serde_json::Value =
            serde_json::from_str(line).expect("eval trace must be valid JSON");
        assert_eq!(v["request_id"], "test-request");
        assert_eq!(v["hand_record_id"], "test-hand");
        assert_eq!(v["engine_build"], native_build());
        assert_eq!(v["latency_ms"], 42);
        assert_eq!(v["request"]["mode"], "pass");
        assert_eq!(v["request"]["pass_dir"], "hold");
        assert_eq!(v["request"]["hand_len"], 13);
        assert_eq!(v["response"]["ok"], true);
        assert_eq!(v["response"]["pass_dir_fallback"], true);
        assert!(v["models"].is_object());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
