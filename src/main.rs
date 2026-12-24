// hailo-rs: Hailo-8 YOLO detection HTTP service. Rust port of hailo_osint_v2.py.
// Endpoints: GET /health, POST /detect (JSON {"image": base64} or raw image bytes).

mod engine;
mod hailort_ffi;
mod image;
mod letterbox;

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64_decode(input: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() / 4 * 3);
    let mut buf = 0u32;
    let mut bits = 0;
    for &b in input {
        if b == b'=' {
            break;
        }
        let v = B64.iter().position(|&c| c == b)? as u32;
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
        }
    }
    Some(out)
}

fn json_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn respond(stream: &mut TcpStream, code: u16, body: &str) {
    let reason = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        500 => "Internal Server Error",
        _ => "OK",
    };
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        code,
        reason,
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn handle_detect(stream: &mut TcpStream, engine: &mut engine::Engine, headers: &str) {
    let content_length: usize = headers
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            if k.trim().eq_ignore_ascii_case("content-length") {
                v.trim().parse().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);

    let mut body = vec![0u8; content_length];
    if content_length > 0 && stream.read_exact(&mut body).is_err() {
        return respond(stream, 400, r#"{"error":"body read failure"}"#);
    }

    // Accept JSON {"image": b64} or raw image bytes (match Python behavior).
    let img_bytes: Vec<u8> = if body.first() == Some(&b'{') {
        match serde_json::from_slice::<serde_json::Value>(&body) {
            Ok(v) => match v.get("image").and_then(|x| x.as_str()) {
                Some(s) => match b64_decode(s.as_bytes()) {
                    Some(b) => b,
                    None => return respond(stream, 400, r#"{"error":"bad base64"}"#),
                },
                None => return respond(stream, 400, r#"{"error":"missing image field"}"#),
            },
            Err(_) => return respond(stream, 400, r#"{"error":"bad json"}"#),
        }
    } else {
        body.clone()
    };

    let rgb = match image::decode_image(&img_bytes) {
        Some(r) => r,
        None => return respond(stream, 400, r#"{"error":"bad image"}"#),
    };

    let conf = 0.40f32;
    match engine::detect(engine, &rgb.data, rgb.w, rgb.h, conf) {
        Ok((dets, _lb, ms)) => {
            let mut dets_json = String::from("[");
            for (i, d) in dets.iter().take(20).enumerate() {
                if i > 0 {
                    dets_json.push(',');
                }
                dets_json.push_str(&format!(
                    "{{\"label\":{},\"conf\":{:.3},\"box\":[{},{},{},{}]}}",
                    json_escape(&d.label),
                    d.conf,
                    d.x1 as i32,
                    d.y1 as i32,
                    d.x2 as i32,
                    d.y2 as i32,
                ));
            }
            dets_json.push(']');
            // ponytail: plates/faces/qr deferred (Python-only extras). Empty arrays
            // keep the client contract; add when OCR/face deps are ported.
            let payload = format!(
                "{{\"model\":{},\"ms\":{:.1},\"detections\":{},\"plates\":[],\"faces\":[],\"qr\":[]}}",
                json_escape(&engine.model_name()),
                ms,
                dets_json
            );
            respond(stream, 200, &payload);
        }
        Err(e) => respond(stream, 500, &format!("{{\"error\":{}}}", json_escape(&e))),
    }
}

fn handle_health(stream: &mut TcpStream, engine: &engine::Engine) {
    let payload = format!(
        "{{\"status\":\"ok\",\"model\":{},\"hef\":{},\"input_uint8\":true,\"devices\":[],\"extras\":{{\"plate_ocr\":false,\"faces\":false,\"qr\":false}}}}",
        json_escape(&engine.model_name()),
        json_escape(&engine.hef_path)
    );
    respond(stream, 200, &payload);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|a| a == "--selftest") {
        // Runnable self-check: letterbox/unletterbox + NMS decode (see tests).
        println!("selftest: run `cargo test` for letterbox + NMS decode asserts");
        return;
        }

    let mut port: u16 = 8090;
    let mut bind = "0.0.0.0".to_string();
    let mut model = std::env::var("OSINT_MODEL")
        .ok()
        .filter(|s| s.ends_with(".hef"))
        .unwrap_or_else(|| "/mnt/btrfs/hailo-models/yolov11m.hef".to_string());

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--port" => {
                port = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(port);
                i += 2;
            }
            "--bind" => {
                bind = args.get(i + 1).cloned().unwrap_or(bind);
                i += 2;
            }
            "--model" => {
                model = args.get(i + 1).cloned().unwrap_or(model);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let mut engine = match engine::Engine::new(&model) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("failed to init engine: {}", e);
            std::process::exit(1);
        }
    };

    let listener = match TcpListener::bind((bind.as_str(), port)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("bind {}:{} failed: {}", bind, port, e);
            std::process::exit(1);
        }
    };
    eprintln!("hailo-rs listening on {}:{} model={}", bind, port, model);

    for stream in listener.incoming() {
        match stream {
            Ok(mut stream) => {
                // Read request line + headers once.
                let mut buf = Vec::new();
                let mut byte = [0u8; 1];
                let header_end;
                loop {
                    if stream.read(&mut byte).is_err() {
                        header_end = buf.len();
                        break;
                    }
                    buf.push(byte[0]);
                    if buf.len() >= 4 && &buf[buf.len() - 4..] == b"\r\n\r\n" {
                        header_end = buf.len();
                        break;
                    }
                    if buf.len() > 64 * 1024 {
                        header_end = buf.len();
                        break;
                    }
                }
                let headers = String::from_utf8_lossy(&buf[..header_end]).to_string();
                let mut parts = headers.lines().next().unwrap_or("").split_whitespace();
                let method = parts.next().unwrap_or("");
                let path = parts.next().unwrap_or("");
                match (method, path) {
                    ("GET", "/health") => handle_health(&mut stream, &engine),
                    ("POST", "/detect") => handle_detect(&mut stream, &mut engine, &headers),
                    _ => respond(&mut stream, 404, r#"{"error":"not found"}"#),
                }
            }
            Err(e) => eprintln!("accept error: {}", e),
        }
    }
}