use crate::api::{
    evaluate_json, load_belief_model, load_pass_model, load_play_model, loaded_models_json,
};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};

/// Env vars (override) and default paths for the optional neural `.ihbn`
/// models auto-loaded by [`run_local_server`]. Drop trained files at the
/// default paths (relative to the server's working directory) and they are
/// picked up on the next start — no rebuild required.
const BELIEF_ENV: &str = "IRONHEART_BELIEF_MODEL";
const PLAY_ENV: &str = "IRONHEART_PLAY_MODEL";
const PASS_ENV: &str = "IRONHEART_PASS_MODEL";
const BELIEF_DEFAULT: &str = "models/belief.ihbn";
const PLAY_DEFAULT: &str = "models/play.ihbn";
const PASS_DEFAULT: &str = "models/pass.ihbn";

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
}

/// Body of `GET /health`. All pre-existing fields are preserved verbatim;
/// `models` reports which neural `.ihbn` models are currently loaded
/// (same `{belief,play,pass}` booleans as `crate::api::loaded_models_json`).
fn health_json() -> String {
    format!(
        "{{\"ok\":true,\"engine\":\"ironheart-v4\",\"mode\":\"native-multicore\",\"models\":{}}}",
        loaded_models_json()
    )
}

/// Start a lightweight, zero-dependency local HTTP JSON server for multi-core native `gm-ultra`.
/// Uses Rayon's persistent worker pool so each worker retains its warm 4 MB exact-DD transposition
/// table across consecutive tricks instead of allocating/destroying it per HTTP request.
pub fn run_local_server(port: u16) {
    // Hot-load trained neural models (env vars / models/*.ihbn) before
    // serving, so every `GrandmasterBot` built by `crate::api` uses them.
    auto_load_neural_models();
    let addr = format!("127.0.0.1:{}", port);
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        panic!("Failed to bind IronHeart local server on {}: {}", addr, e);
    });
    println!(
        "IronHeart v5 Local Native Server listening on http://{}",
        addr
    );
    println!("  GET  /health  -> status check (includes loaded neural models)");
    println!("  POST /eval    -> evaluate Hearts hand/pass JSON (persistent TT pool)");
    println!("Press Ctrl+C to stop.");

    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                rayon::spawn(move || handle_client(stream));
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
        let resp_json = evaluate_json(&body_str);
        write_response(&mut stream, "200 OK", "application/json", &resp_json);
        return;
    }

    if method == "POST" && path == "/log" {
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
        if reader.read_exact(&mut buf).is_ok() {
            let line = String::from_utf8_lossy(&buf).replace('\n', " ");
            let _ = std::fs::create_dir_all("ml/data");
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open("ml/data/live_hands.jsonl")
            {
                let _ = writeln!(f, "{}", line);
            }
        }
        write_response(&mut stream, "200 OK", "application/json", r#"{"ok":true}"#);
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
        assert!(
            v["models"].is_object(),
            "health must include models: {body}"
        );
        for kind in ["belief", "play", "pass"] {
            assert!(
                v["models"][kind].is_boolean(),
                "models.{kind} must be bool: {body}"
            );
        }
    }
}
