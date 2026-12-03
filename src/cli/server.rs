use crate::api::evaluate_json;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;

/// Start a lightweight, zero-dependency local HTTP JSON server for multi-core native `gm-deep`.
/// The IronHeart Chrome Extension works standalone via built-in WebAssembly, and optionally
/// connects here (`http://127.0.0.1:<port>/eval`) for multi-threaded native speed.
pub fn run_local_server(port: u16) {
    let addr = format!("127.0.0.1:{}", port);
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        panic!("Failed to bind IronHeart local server on {}: {}", addr, e);
    });
    println!("IronHeart v4 Local Native Server listening on http://{}", addr);
    println!("  GET  /health  -> status check");
    println!("  POST /eval    -> evaluate CardGames.io hand/pass JSON");
    println!("Press Ctrl+C to stop.");

    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                thread::spawn(move || handle_client(stream));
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
        let body = r#"{"ok":true,"engine":"ironheart-v4","mode":"native-multicore"}"#;
        write_response(&mut stream, "200 OK", "application/json", body);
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

    write_response(
        &mut stream,
        "404 Not Found",
        "application/json",
        r#"{"ok":false,"error":"Not found"}"#,
    );
}
