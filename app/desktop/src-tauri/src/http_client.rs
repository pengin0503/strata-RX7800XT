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

/// Like `http_request`, with an optional body (sent as given; the caller sets content-type in `headers`).
pub(crate) fn http_request_body(
    method: &str,
    url: &str,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> Result<(String, String), String> {
    let rest = url.strip_prefix("http://").ok_or("only http:// is supported")?;
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let mut stream = std::net::TcpStream::connect_timeout(
        &authority.parse().map_err(|e| format!("bad authority {authority}: {e}"))?,
        Duration::from_millis(800),
    )
    .map_err(|e| e.to_string())?;
    stream
        .set_read_timeout(Some(Duration::from_secs(20)))
        .map_err(|e| e.to_string())?;
    let extra: String = headers.iter().map(|(k, v)| format!("{k}: {v}\r\n")).collect();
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
    let mut buf = String::new();
    stream.read_to_string(&mut buf).map_err(|e| e.to_string())?;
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
    let mut stream = std::net::TcpStream::connect_timeout(
        &authority.parse().map_err(|e| format!("bad authority {authority}: {e}"))?,
        Duration::from_millis(800),
    )
    .map_err(|e| e.to_string())?;
    stream
        .set_read_timeout(Some(Duration::from_millis(1500)))
        .map_err(|e| e.to_string())?;
    stream
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\n\r\n").as_bytes())
        .map_err(|e| e.to_string())?;
    let mut buf = String::new();
    stream.read_to_string(&mut buf).map_err(|e| e.to_string())?;
    let status = buf.lines().next().unwrap_or_default().to_string();
    let body = buf.split_once("\r\n\r\n").map(|(_, b)| b.to_string()).unwrap_or_default();
    Ok((status, body))
}
