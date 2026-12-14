//! Minimal blocking loopback HTTP helpers for the Tauri desktop shell.
//!
//! Keeps health probes and clean-shutdown POSTs dependency-free (no async runtime needed
//! in the Linux supervisor process).

use std::io::{Read, Write};
use std::time::Duration;

use crate::identity;

/// A minimal blocking HTTP POST with no body (the shell's one clean-stop request). Returns the status line.
pub(crate) fn http_post(url: &str, headers: &[(&str, &str)]) -> Result<String, String> {
    http_request("POST", url, headers).map(|(status, _)| status)
}

/// GET returning the response body (the self-test reads `/api/control/status`).
pub(crate) fn http_get_body(url: &str) -> Result<(String, String), String> {
    http_request("GET", url, &[])
}

pub(crate) fn http_request(method: &str, url: &str, headers: &[(&str, &str)]) -> Result<(String, String), String> {
    http_request_body(method, url, headers, None)
}

const MAX_HTTP_RESPONSE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_HEALTH_RESPONSE_BYTES: u64 = 256 * 1024;

fn has_header_ctl(s: &str) -> bool {
    s.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0)
}

fn read_bounded_utf8(stream: &mut std::net::TcpStream, limit: u64) -> Result<String, String> {
    let mut raw = Vec::with_capacity(512);
    stream
        .take(limit.saturating_add(1))
        .read_to_end(&mut raw)
        .map_err(|e| e.to_string())?;
    if (raw.len() as u64) > limit {
        return Err(format!("HTTP response exceeded {limit} bytes"));
    }
    String::from_utf8(raw).map_err(|e| e.to_string())
}

/// Like `http_request`, with an optional body (sent as given; the caller sets content-type in `headers`).
pub(crate) fn http_request_body(
    method: &str,
    url: &str,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> Result<(String, String), String> {
    if method.is_empty() || method.bytes().any(|b| b.is_ascii_whitespace() || b.is_ascii_control()) {
        return Err("invalid HTTP method".into());
    }
    let rest = url.strip_prefix("http://").ok_or("only http:// is supported")?;
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    if has_header_ctl(authority) || has_header_ctl(path) || path.bytes().any(|b| b.is_ascii_whitespace()) {
        return Err("invalid HTTP request target".into());
    }
    let mut extra = String::new();
    for (k, v) in headers {
        if k.is_empty() || has_header_ctl(k) || k.contains(':') || has_header_ctl(v) {
            return Err("invalid HTTP header".into());
        }
        extra.push_str(k);
        extra.push_str(": ");
        extra.push_str(v);
        extra.push_str("\r\n");
    }
    let mut stream = std::net::TcpStream::connect_timeout(
        &authority.parse().map_err(|e| format!("bad authority {authority}: {e}"))?,
        Duration::from_millis(800),
    )
    .map_err(|e| e.to_string())?;
    stream
        .set_read_timeout(Some(Duration::from_secs(20)))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .map_err(|e| e.to_string())?;
    stream
        .write_all(
            format!(
                "{method} {path} HTTP/1.1\r\nHost: {authority}\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.map(str::len).unwrap_or(0),
                body.unwrap_or("")
            )
            .as_bytes(),
        )
        .map_err(|e| e.to_string())?;
    let buf = read_bounded_utf8(&mut stream, MAX_HTTP_RESPONSE_BYTES)?;
    let status = buf.lines().next().unwrap_or_default().to_string();
    let response = buf.split_once("\r\n\r\n").map(|(_, b)| b.to_string()).unwrap_or_default();
    Ok((status, response))
}

/// Who answers `/api/health` on this loopback port: the App Host, a Strata model server from the Terminal, or something else / nothing.
pub(crate) fn health_answer(port: u16) -> identity::Answer {
    match ureq_get(&format!("http://127.0.0.1:{port}/api/health")) {
        Ok((status, body)) => identity::classify_health(&status, &body),
        Err(_) => identity::Answer::Other,
    }
}

/// A minimal blocking HTTP GET, so the shell needs no async runtime for one health probe.
pub(crate) fn ureq_get_ok(url: &str) -> Result<bool, String> {
    ureq_get(url).map(|(status, _)| status.contains(" 200") || status.contains(" 204"))
}

/// The same GET with a short read timeout, returning the status line and the body.
pub(crate) fn ureq_get(url: &str) -> Result<(String, String), String> {
    let rest = url.strip_prefix("http://").ok_or("only http:// is supported")?;
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    if has_header_ctl(authority) || has_header_ctl(path) || path.bytes().any(|b| b.is_ascii_whitespace()) {
        return Err("invalid HTTP request target".into());
    }
    let mut stream = std::net::TcpStream::connect_timeout(
        &authority.parse().map_err(|e| format!("bad authority {authority}: {e}"))?,
        Duration::from_millis(800),
    )
    .map_err(|e| e.to_string())?;
    stream
        .set_read_timeout(Some(Duration::from_millis(1500)))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(Duration::from_millis(1500)))
        .map_err(|e| e.to_string())?;
    stream
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\n\r\n").as_bytes())
        .map_err(|e| e.to_string())?;
    let buf = read_bounded_utf8(&mut stream, MAX_HEALTH_RESPONSE_BYTES)?;
    let status = buf.lines().next().unwrap_or_default().to_string();
    let body = buf.split_once("\r\n\r\n").map(|(_, b)| b.to_string()).unwrap_or_default();
    Ok((status, body))
}
