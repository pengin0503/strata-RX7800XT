//! The shell's half of the app update: Tauri's signed updater behind a loopback bridge for the App Host.
//!
//! The UI is served by the App Host, so it cannot call Tauri's updater plugin; and the host is Node, which has no updater.
//! The shell therefore opens one loopback listener, protected by a random token it hands only to the host it started
//! (`STRATA_SHELL_BRIDGE`, `STRATA_SHELL_TOKEN`), and the host's `app-updater.mjs` talks to it:
//!
//!   GET  /app-update/check    -> { available, version, current, notes }   (signature-verified metadata from the feed)
//!   POST /app-update/install  -> starts download + install in the background
//!   GET  /app-update/status   -> { state: idle|downloading|installing|done|error, downloaded, total, version, error }
//!
//! The update itself is Tauri's: it downloads the installer, checks its minisign signature against the public key in
//! `tauri.conf.json` (`plugins.updater.pubkey`, the owner's separate updater key) and installs. A check or an install happens
//! only when the user presses "Check for updates" / "Update Strata"; nothing here runs on start, and nothing here touches
//! engines or models (those are Control's component updater: `strata update`).

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(not(feature = "rx7800xt-custom"))]
use std::sync::Mutex;
use std::sync::{mpsc, Arc};
use std::time::Duration;

use tauri::AppHandle;
#[cfg(not(feature = "rx7800xt-custom"))]
use tauri_plugin_updater::UpdaterExt;

/// Where an endpoint other than the one in `tauri.conf.json` may come from: a local test feed. Only loopback or https.
#[cfg_attr(feature = "rx7800xt-custom", allow(dead_code))]
const ENDPOINT_ENV: &str = "STRATA_UPDATE_APP_ENDPOINT";

/// Environment variables that point Strata Desktop at a custom profile/storage layout (e.g. a user launcher script).
#[cfg_attr(feature = "rx7800xt-custom", allow(dead_code))]
const CUSTOM_PROFILE_ENVS: [&str; 6] = [
    "STRATA_DESKTOP_DATA_DIR",
    "STRATA_HOME",
    "STRATA_MODELS_DIR",
    "STRATA_WORKSPACE",
    "STRATA_INSTALL_DIR",
    "STRATA_DATA_DIR",
];

/// Strip Windows verbatim prefix (`\\?\`) and surrounding quotes from a path string.
#[cfg_attr(feature = "rx7800xt-custom", allow(dead_code))]
fn strip_win_prefix(raw: &str) -> String {
    let trimmed = raw.trim().trim_matches('"');
    if let Some(rest) = trimmed.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = trimmed.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Normalize a Windows directory path for case-insensitive equality comparison (Issue #6573).
#[cfg_attr(feature = "rx7800xt-custom", allow(dead_code))]
pub(crate) fn normalize_install_dir(raw: &str) -> String {
    let clean = strip_win_prefix(raw).replace('/', "\\");
    let trimmed = clean.trim_end_matches('\\');
    if trimmed.len() == 2 && trimmed.ends_with(':') {
        format!("{}\\", trimmed.to_ascii_lowercase())
    } else {
        trimmed.to_ascii_lowercase()
    }
}

/// True when `running` and `registered` are both known and point to different folders.
#[cfg_attr(feature = "rx7800xt-custom", allow(dead_code))]
pub(crate) fn install_path_mismatch(running: Option<&Path>, registered: Option<&Path>) -> bool {
    match (running, registered) {
        (Some(a), Some(b)) => {
            let na = normalize_install_dir(&a.to_string_lossy());
            let nb = normalize_install_dir(&b.to_string_lossy());
            !na.is_empty() && !nb.is_empty() && na != nb
        }
        _ => false,
    }
}

/// Return active custom profile override environment variable names (non-empty) on this process.
#[cfg_attr(feature = "rx7800xt-custom", allow(dead_code))]
pub(crate) fn custom_profile_env_vars() -> Vec<String> {
    CUSTOM_PROFILE_ENVS
        .iter()
        .filter(|k| std::env::var_os(k).map(|v| !v.is_empty()).unwrap_or(false))
        .map(|k| (*k).to_string())
        .collect()
}

/// Validate that a directory is a safe, real target for NSIS `/D=<dir>` (absolute, no quotes/newlines, not inside temp or `%LOCALAPPDATA%\Strata`).
#[cfg_attr(feature = "rx7800xt-custom", allow(dead_code))]
pub(crate) fn safe_installer_target_dir(dir: &Path, temp_dir: Option<&Path>, local_app_data: Option<&Path>) -> Option<String> {
    let stripped = strip_win_prefix(&dir.to_string_lossy());
    let clean = stripped.trim_end_matches(['\\', '/']);
    if clean.is_empty() || clean.contains('"') || clean.chars().any(|c| c.is_control()) {
        return None;
    }
    let looks_abs = clean.starts_with(r"\\")
        || (clean.len() >= 3 && clean.as_bytes()[0].is_ascii_alphabetic() && clean.as_bytes()[1] == b':' && (clean.as_bytes()[2] == b'\\' || clean.as_bytes()[2] == b'/'))
        || dir.is_absolute();
    if !looks_abs {
        return None;
    }
    let norm = normalize_install_dir(clean);
    if let Some(tmp) = temp_dir {
        let tn = normalize_install_dir(&tmp.to_string_lossy());
        if !tn.is_empty() && (norm == tn || norm.starts_with(&format!("{tn}\\"))) {
            return None;
        }
    }
    if let Some(lad) = local_app_data {
        let data_dir = normalize_install_dir(&lad.join("Strata").to_string_lossy());
        if !data_dir.is_empty() && norm == data_dir {
            return None;
        }
    }
    Some(clean.to_string())
}

/// Build the NSIS updater arguments: `/P /R /UPDATE`, plus an optional unquoted `/D=<dir>` (must be the final NSIS argument).
#[cfg_attr(feature = "rx7800xt-custom", allow(dead_code))]
pub(crate) fn installer_cli_args(target_dir: Option<&Path>, temp_dir: Option<&Path>, local_app_data: Option<&Path>) -> (Vec<&'static str>, Option<String>) {
    let base = vec!["/P", "/R", "/UPDATE"];
    let d_arg = target_dir
        .and_then(|d| safe_installer_target_dir(d, temp_dir, local_app_data))
        .map(|clean| format!("/D={clean}"));
    (base, d_arg)
}

/// Directory containing the currently running desktop executable.
#[cfg(not(feature = "rx7800xt-custom"))]
fn running_install_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let parent = exe.parent()?;
    Some(PathBuf::from(strip_win_prefix(&parent.to_string_lossy())))
}

/// Windows: read the registered install folder from HKCU (`Software\Strata\Strata` or `Uninstall\Strata\InstallLocation`).
#[cfg(all(windows, not(feature = "rx7800xt-custom")))]
fn registered_install_dir() -> Option<PathBuf> {
    use std::ffi::OsString;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};

    const HKEY_CURRENT_USER: isize = 0x8000_0001_u32 as isize;
    const RRF_RT_REG_SZ: u32 = 0x0000_0002;
    const RRF_RT_REG_EXPAND_SZ: u32 = 0x0000_0004;

    #[link(name = "advapi32")]
    extern "system" {
        fn RegGetValueW(
            hkey: isize,
            subkey: *const u16,
            value: *const u16,
            flags: u32,
            pdw_type: *mut u32,
            pv_data: *mut u16,
            pcb_data: *mut u32,
        ) -> i32;
    }

    fn read_hkcu_str(subkey: &str, value_name: Option<&str>) -> Option<String> {
        let wide = |s: &str| std::ffi::OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect::<Vec<u16>>();
        let sk = wide(subkey);
        let vn = value_name.map(wide);
        let vn_ptr = vn.as_ref().map_or(std::ptr::null(), |v| v.as_ptr());
        let mut bytes: u32 = 0;
        let flags = RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ;
        let rc = unsafe { RegGetValueW(HKEY_CURRENT_USER, sk.as_ptr(), vn_ptr, flags, std::ptr::null_mut(), std::ptr::null_mut(), &mut bytes) };
        if rc != 0 || bytes < 2 || bytes > 65_536 {
            return None;
        }
        let mut buf = vec![0u16; (bytes as usize).saturating_add(1) / 2];
        let rc2 = unsafe { RegGetValueW(HKEY_CURRENT_USER, sk.as_ptr(), vn_ptr, flags, std::ptr::null_mut(), buf.as_mut_ptr(), &mut bytes) };
        if rc2 != 0 {
            return None;
        }
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        let s = OsString::from_wide(&buf[..len]).to_string_lossy().trim().trim_matches('"').to_string();
        if s.is_empty() { None } else { Some(s) }
    }

    read_hkcu_str(r"Software\Strata\Strata", None)
        .or_else(|| read_hkcu_str(r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Strata", Some("InstallLocation")))
        .map(|s| PathBuf::from(strip_win_prefix(&s)))
}

#[cfg(all(not(windows), not(feature = "rx7800xt-custom")))]
fn registered_install_dir() -> Option<PathBuf> {
    None
}

#[cfg(not(feature = "rx7800xt-custom"))]
fn install_location_fields() -> serde_json::Map<String, serde_json::Value> {
    let mut map = serde_json::Map::new();
    let running = running_install_dir();
    let registered = registered_install_dir();
    let mismatch = install_path_mismatch(running.as_deref(), registered.as_deref());
    if let Some(ref r) = running {
        map.insert("installDir".into(), serde_json::json!(r.to_string_lossy()));
    }
    if let Some(ref reg) = registered {
        map.insert("registeredInstallDir".into(), serde_json::json!(reg.to_string_lossy()));
    }
    map.insert("installPathMismatch".into(), serde_json::json!(mismatch));
    let custom_env = custom_profile_env_vars();
    if !custom_env.is_empty() {
        map.insert("customProfileEnv".into(), serde_json::json!(custom_env));
    }
    map
}

#[derive(Clone, Default)]
#[cfg_attr(feature = "rx7800xt-custom", allow(dead_code))]
struct Progress {
    state: &'static str,
    downloaded: u64,
    total: u64,
    version: Option<String>,
    error: Option<String>,
}

#[cfg(not(feature = "rx7800xt-custom"))]
struct StagedUpdate {
    update: tauri_plugin_updater::Update,
    bytes: Vec<u8>,
}

#[cfg_attr(feature = "rx7800xt-custom", allow(dead_code))]
impl Progress {
    fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "state": if self.state.is_empty() { "idle" } else { self.state },
            "downloaded": self.downloaded, "total": self.total, "version": self.version, "error": self.error,
        })
    }
}

/// What the host needs to find the bridge.
pub struct Bridge {
    pub url: String,
    pub token: String,
}

#[cfg_attr(feature = "rx7800xt-custom", allow(dead_code))]
fn endpoint_override() -> Option<String> {
    let url = std::env::var(ENDPOINT_ENV).ok()?;
    if url.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return None;
    }
    if url.starts_with("https://") {
        return Some(url);
    }
    let rest = url
        .strip_prefix("http://127.0.0.1:")
        .or_else(|| url.strip_prefix("http://localhost:"))?;
    let port_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let port_str = &rest[..port_end];
    if !port_str.is_empty() && port_str.bytes().all(|b| b.is_ascii_digit()) && port_str.parse::<u16>().is_ok() {
        Some(url)
    } else {
        None
    }
}

#[cfg(not(feature = "rx7800xt-custom"))]
fn updater_for(app: &AppHandle) -> Result<tauri_plugin_updater::Updater, String> {
    match endpoint_override() {
        Some(url) => {
            let url: tauri::Url = url.parse().map_err(|e| format!("bad update endpoint: {e}"))?;
            app.updater_builder().endpoints(vec![url]).map_err(|e| e.to_string())?.build().map_err(|e| e.to_string())
        }
        None => app.updater().map_err(|e| e.to_string()),
    }
}

#[cfg(not(feature = "rx7800xt-custom"))]
async fn check(app: &AppHandle) -> Result<serde_json::Value, String> {
    let updater = updater_for(app)?;
    let mut out = match updater.check().await.map_err(|e| e.to_string())? {
        Some(update) => serde_json::json!({
            "available": true, "version": update.version, "current": update.current_version, "notes": update.body,
        }),
        None => serde_json::json!({ "available": false, "current": app.package_info().version.to_string() }),
    };
    if let Some(obj) = out.as_object_mut() {
        obj.extend(install_location_fields());
    }
    Ok(out)
}

#[cfg(not(feature = "rx7800xt-custom"))]
fn lock_unpoisoned<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(not(feature = "rx7800xt-custom"))]
fn record_error(progress: &Mutex<Progress>, message: String) {
    let mut p = lock_unpoisoned(progress);
    p.state = "error";
    p.error = Some(message);
}

#[cfg(not(feature = "rx7800xt-custom"))]
async fn stage_download(app: &AppHandle, progress: &Arc<Mutex<Progress>>) -> Result<StagedUpdate, String> {
    let updater = updater_for(app)?;
    let update = match updater.check().await.map_err(|e| e.to_string())? {
        Some(update) => update,
        None => return Err("There is no newer version of the Strata app.".into()),
    };
    {
        let mut p = lock_unpoisoned(&progress);
        *p = Progress { state: "downloading", version: Some(update.version.clone()), ..Default::default() };
    }
    let on_chunk = {
        let progress = progress.clone();
        move |chunk: usize, total: Option<u64>| {
            let mut p = lock_unpoisoned(&progress);
            p.downloaded = p.downloaded.saturating_add(chunk as u64);
            p.total = total.unwrap_or(p.total);
        }
    };
    let bytes = update.download(on_chunk, || {}).await.map_err(|e| e.to_string())?;
    Ok(StagedUpdate { update, bytes })
}

#[cfg(not(feature = "rx7800xt-custom"))]
async fn apply_bytes(app: AppHandle, staged_update: StagedUpdate, progress: Arc<Mutex<Progress>>) {
    lock_unpoisoned(&progress).state = "installing";
    #[cfg(windows)]
    {
        // Stop the App Host and Control Python tree before starting NSIS so DLLs/_bz2.pyd are unlocked (#7396).
        let app_stop = app.clone();
        let _ = tauri::async_runtime::spawn_blocking(move || crate::stop_host(&app_stop)).await;
    }
    // Tauri checked the installer's minisign signature during `update.download`. On Windows this app lives in a kill-on-close
    // Job Object, so `launch_installer` starts NSIS outside the job before exiting; elsewhere `update.install` replaces in place.
    match launch_installer(&staged_update.update.version, &staged_update.bytes) {
        Ok(()) => {
            lock_unpoisoned(&progress).state = "done";
            app.exit(0);
        }
        Err(first) => match staged_update.update.install(&staged_update.bytes) {
            Ok(()) => {
                lock_unpoisoned(&progress).state = "done";
                app.restart();
            }
            Err(e) => record_error(&progress, format!("{first}; {e}")),
        },
    }
}

#[cfg(not(feature = "rx7800xt-custom"))]
async fn download_only(app: AppHandle, progress: Arc<Mutex<Progress>>, staged: Arc<Mutex<Option<StagedUpdate>>>) {
    match stage_download(&app, &progress).await {
        Ok(ready) => {
            *lock_unpoisoned(&staged) = Some(ready);
            lock_unpoisoned(&progress).state = "staged";
        }
        Err(message) => record_error(&progress, message),
    }
}

#[cfg(not(feature = "rx7800xt-custom"))]
async fn install(app: AppHandle, progress: Arc<Mutex<Progress>>, staged: Arc<Mutex<Option<StagedUpdate>>>) {
    let existing = lock_unpoisoned(&staged).take();
    let ready = match existing {
        Some(s) => s,
        None => match stage_download(&app, &progress).await {
            Ok(s) => s,
            Err(message) => {
                record_error(&progress, message);
                return;
            }
        },
    };
    apply_bytes(app, ready, progress).await;
}

/// Create a fresh, per-run randomized update staging directory using `create_dir` so a
/// pre-existing directory or symlink/reparse point at a predictable path is always refused.
#[cfg_attr(any(not(windows), feature = "rx7800xt-custom"), allow(dead_code))]
pub(crate) fn create_unique_update_dir(temp: &Path, version: &str) -> Result<PathBuf, String> {
    let safe_version: String = version
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') { c } else { '_' })
        .collect();
    let safe_version = safe_version.trim_matches('.');
    let ver = if safe_version.is_empty() { "unknown" } else { safe_version };
    let token = crate::random_token();
    let nonce = token.get(..16).unwrap_or("0");
    let dir = temp.join(format!("strata-app-update-{ver}-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&dir).map_err(|e| format!("could not create staging directory: {e}"))?;
    let meta = std::fs::symlink_metadata(&dir).map_err(|e| format!("could not verify staging directory: {e}"))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        let _ = std::fs::remove_dir(&dir);
        return Err("refusing unsafe update staging directory".into());
    }
    Ok(dir)
}

/// Windows: write the verified installer to a fresh per-run temp folder and start it detached and outside the app's Job Object.
/// Passes `/D=<running_install_dir>` as the final unquoted NSIS argument (#6573) so a manually relocated installation
/// updates in place and refreshes Windows's registered install path instead of updating a stale old folder.
#[cfg(all(windows, not(feature = "rx7800xt-custom")))]
fn launch_installer(version: &str, bytes: &[u8]) -> Result<(), String> {
    use std::os::windows::process::CommandExt;
    const CREATE_BREAKAWAY_FROM_JOB: u32 = 0x0100_0000;
    const DETACHED_PROCESS: u32 = 0x0000_0008;
    let temp = std::env::temp_dir();
    let dir = create_unique_update_dir(&temp, version)?;
    let installer = dir.join("installer.exe");
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&installer)
        .map_err(|e| e.to_string())?;
    file.write_all(bytes).map_err(|e| e.to_string())?;
    drop(file);
    let running = running_install_dir();
    let local_app_data = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    let (base_args, d_arg) = installer_cli_args(running.as_deref(), Some(&temp), local_app_data.as_deref());
    let mut cmd = std::process::Command::new(&installer);
    cmd.args(&base_args);
    if let Some(d) = d_arg {
        // NSIS requires `/D=...` to be the final unquoted argument even when the path contains spaces.
        cmd.raw_arg(d);
    }
    cmd.creation_flags(CREATE_BREAKAWAY_FROM_JOB | DETACHED_PROCESS)
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("could not start the installer outside the app: {e}"))
}

/// Elsewhere the plugin's own install is used (the installer replaces the app in place).
#[cfg(all(not(windows), not(feature = "rx7800xt-custom")))]
fn launch_installer(_version: &str, _bytes: &[u8]) -> Result<(), String> {
    Err("not Windows".into())
}

fn respond(stream: &mut TcpStream, status: &str, body: &serde_json::Value) {
    let text = body.to_string();
    let _ = stream.write_all(
        format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
            text.len()
        )
        .as_bytes(),
    );
}

fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// The loopback bridge is served on its own thread. Window construction is an
/// OS UI operation, so wait for Tauri's main thread to finish it before
/// answering the host. In particular, WebView2 and macOS reject window work
/// from this listener thread.
fn set_title_on_main_thread(app: &AppHandle, title: &str) -> bool {
    let (sent, received) = mpsc::sync_channel(1);
    let app_for_main = app.clone();
    let title = title.to_owned();
    if app
        .run_on_main_thread(move || {
            let ok = tauri::Manager::get_webview_window(&app_for_main, "main")
                .map(|w| w.set_title(&title).is_ok())
                .unwrap_or(false);
            let _ = sent.send(ok);
        })
        .is_err()
    {
        return false;
    }
    received.recv_timeout(Duration::from_secs(2)).unwrap_or(false)
}

fn open_monitor_window_on_main_thread(app: &AppHandle, host_port: u16) -> Result<(), String> {
    let (sent, received) = mpsc::sync_channel(1);
    let app_for_main = app.clone();
    app.run_on_main_thread(move || {
        let result = crate::open_monitor_window(&app_for_main, host_port);
        let _ = sent.send(result);
    }).map_err(|e| format!("could not schedule the monitor window: {e}"))?;
    received.recv_timeout(Duration::from_secs(5))
        .map_err(|_| "the monitor window did not open on the UI thread in time".to_string())?
}

fn open_helper_window_on_main_thread(app: &AppHandle, host_port: u16, session: &str, helper: &str, name: &str) -> Result<(), String> {
    let (sent, received) = mpsc::sync_channel(1);
    let app_for_main = app.clone();
    let session = session.to_owned();
    let helper = helper.to_owned();
    let name = name.to_owned();
    app.run_on_main_thread(move || {
        let result = crate::open_helper_window(&app_for_main, host_port, &session, &helper, &name);
        let _ = sent.send(result);
    }).map_err(|e| format!("could not schedule the helper window: {e}"))?;
    received.recv_timeout(Duration::from_secs(5))
        .map_err(|_| "the helper window did not open on the UI thread in time".to_string())?
}

fn handle(
    mut stream: TcpStream,
    app: &AppHandle,
    token: &str,
    host_port: u16,
    #[cfg(not(feature = "rx7800xt-custom"))]
    progress: &Arc<Mutex<Progress>>,
    #[cfg(not(feature = "rx7800xt-custom"))]
    staged: &Arc<Mutex<Option<StagedUpdate>>>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    while !buf.windows(4).any(|w| w == b"\r\n\r\n") && buf.len() < 8192 {
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
        }
    }
    let head_raw = String::from_utf8_lossy(&buf);
    let head = head_raw.split_once("\r\n\r\n").map_or(head_raw.as_ref(), |(h, _)| h);
    let mut lines = head.lines();
    let request = lines.next().unwrap_or_default();
    let supplied = lines
        .find_map(|l| {
            let (name, val) = l.split_once(':')?;
            name.trim().eq_ignore_ascii_case("authorization").then_some(val)
        })
        .map(|v| {
            let trimmed = v.trim();
            trimmed.strip_prefix("Bearer ").unwrap_or(trimmed)
        })
        .unwrap_or("");
    if !same(supplied, token) {
        return respond(&mut stream, "401 Unauthorized", &serde_json::json!({ "error": "not allowed" }));
    }
    let mut parts = request.split_whitespace();
    let (method, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    match (method, path) {
        #[cfg(feature = "rx7800xt-custom")]
        ("GET" | "POST", p) if p.starts_with("/app-update/") => {
            respond(
                &mut stream,
                "403 Forbidden",
                &serde_json::json!({ "error": "upstream app updater is disabled in rx7800xt-custom builds" }),
            );
        }
        #[cfg(not(feature = "rx7800xt-custom"))]
        ("GET", "/app-update/check") => match tauri::async_runtime::block_on(check(app)) {
            Ok(value) => respond(&mut stream, "200 OK", &value),
            Err(e) => respond(&mut stream, "502 Bad Gateway", &serde_json::json!({ "error": e })),
        },
        #[cfg(not(feature = "rx7800xt-custom"))]
        ("POST", "/app-update/download") => {
            let snap = {
                let mut p = lock_unpoisoned(progress);
                if p.state == "downloading" || p.state == "installing" {
                    return respond(&mut stream, "409 Conflict", &serde_json::json!({ "error": "An app update is already running." }));
                }
                if p.state == "staged" && lock_unpoisoned(staged).is_some() {
                    return respond(&mut stream, "200 OK", &p.json());
                }
                *p = Progress { state: "downloading", ..Default::default() };
                p.json()
            };
            tauri::async_runtime::spawn(download_only(app.clone(), progress.clone(), staged.clone()));
            respond(&mut stream, "202 Accepted", &snap);
        }
        #[cfg(not(feature = "rx7800xt-custom"))]
        ("POST", "/app-update/apply") => {
            let (ready, snap) = {
                let mut p = lock_unpoisoned(progress);
                if p.state == "downloading" || p.state == "installing" {
                    return respond(&mut stream, "409 Conflict", &serde_json::json!({ "error": "An app update is already running." }));
                }
                let Some(taken) = lock_unpoisoned(staged).take() else {
                    return respond(&mut stream, "409 Conflict", &serde_json::json!({ "error": "No downloaded app update is staged." }));
                };
                p.state = "installing";
                (taken, p.json())
            };
            respond(&mut stream, "202 Accepted", &snap);
            tauri::async_runtime::spawn(apply_bytes(app.clone(), ready, progress.clone()));
        }
        #[cfg(not(feature = "rx7800xt-custom"))]
        ("POST", "/app-update/install") => {
            let snap = {
                let mut p = lock_unpoisoned(progress);
                if p.state == "downloading" || p.state == "installing" {
                    return respond(&mut stream, "409 Conflict", &serde_json::json!({ "error": "An app update is already running." }));
                }
                *p = Progress { state: "downloading", ..Default::default() };
                p.json()
            };
            tauri::async_runtime::spawn(install(app.clone(), progress.clone(), staged.clone()));
            respond(&mut stream, "202 Accepted", &snap);
        }
        #[cfg(not(feature = "rx7800xt-custom"))]
        ("GET", "/app-update/status") => respond(&mut stream, "200 OK", &lock_unpoisoned(&progress).json()),
        ("POST", "/shell/monitor-window") => match open_monitor_window_on_main_thread(app, host_port) {
            Ok(()) => respond(&mut stream, "200 OK", &serde_json::json!({ "opened": true })),
            Err(e) => respond(&mut stream, "400 Bad Request", &serde_json::json!({ "error": e })),
        },
        ("POST", p) if p.starts_with("/shell/helper?") => {
            let session = crate::shell::query_value(p, "sessionId").unwrap_or_default();
            let helper = crate::shell::query_value(p, "helperId").unwrap_or_default();
            let name = crate::shell::clean_text(&crate::shell::query_value(p, "name").unwrap_or_default(), 80);
            match open_helper_window_on_main_thread(app, host_port, &session, &helper, &name) {
                Ok(()) => respond(&mut stream, "200 OK", &serde_json::json!({ "opened": true })),
                Err(e) => respond(&mut stream, "400 Bad Request", &serde_json::json!({ "error": e })),
            }
        }
        ("POST", p) if p.starts_with("/shell/title") => {
            let title = crate::shell::clean_text(&crate::shell::query_value(p, "title").unwrap_or_default(), 120);
            let updated = if !title.is_empty() {
                set_title_on_main_thread(app, &title)
            } else {
                false
            };
            respond(&mut stream, "200 OK", &serde_json::json!({ "updated": updated }))
        }
        ("POST", p) if p.starts_with("/shell/autostart") => {
            let enabled = matches!(crate::shell::query_value(p, "enabled").as_deref(), Some("1") | Some("true"));
            let updated = crate::shell::apply_autostart(enabled).is_ok();
            respond(&mut stream, "200 OK", &serde_json::json!({ "updated": updated, "enabled": enabled }))
        }
        // The host asks for a desktop notification (an approval is waiting): title and body are in the query, bounded and cleaned here.
        ("POST", p) if p.starts_with("/shell/notify") => {
            let title = crate::shell::clean_text(&crate::shell::query_value(p, "title").unwrap_or_default(), 120);
            let body = crate::shell::clean_text(&crate::shell::query_value(p, "body").unwrap_or_default(), 300);
            #[cfg(not(target_os = "linux"))]
            let shown = crate::shell::notify(app, &title, &body);
            #[cfg(target_os = "linux")]
            let shown = false;
            respond(&mut stream, "200 OK", &serde_json::json!({ "shown": shown }))
        }
        _ => respond(&mut stream, "404 Not Found", &serde_json::json!({ "error": "unknown route" })),
    }
}

const STALE_TEMP_UPDATE_AGE: Duration = Duration::from_secs(24 * 3600);

/// Sweep stale `strata-app-update-*` temporary installer folders older than `max_age`.
pub(crate) fn sweep_stale_temp_updates(temp_dir: &Path, now: std::time::SystemTime, max_age: Duration) -> usize {
    let Ok(entries) = std::fs::read_dir(temp_dir) else { return 0 };
    let mut removed = 0usize;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else { continue };
        if !name_str.starts_with("strata-app-update-") {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
            continue;
        }
        let is_stale = meta
            .modified()
            .ok()
            .and_then(|m| now.duration_since(m).ok())
            .map(|age| age > max_age)
            .unwrap_or(false);
        if is_stale && std::fs::remove_dir_all(entry.path()).is_ok() {
            removed += 1;
        }
    }
    removed
}

const MAX_BRIDGE_WORKERS: usize = 16;

struct WorkerGuard(Arc<AtomicUsize>);

impl Drop for WorkerGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Open the bridge on a free loopback port. Returns None if the listener cannot be bound (the app then simply has no
/// in-app update; the Terminal's `strata update --app` still works).
pub fn start(app: &AppHandle, token: String, host_port: u16) -> Option<Bridge> {
    let listener = TcpListener::bind(("127.0.0.1", 0)).ok()?;
    let port = listener.local_addr().ok()?.port();
    #[cfg(not(feature = "rx7800xt-custom"))]
    let progress = Arc::new(Mutex::new(Progress::default()));
    #[cfg(not(feature = "rx7800xt-custom"))]
    let staged = Arc::new(Mutex::new(None));
    let app = app.clone();
    let secret = Arc::new(token.clone());
    let active_workers = Arc::new(AtomicUsize::new(0));
    std::thread::spawn(move || {
        let _ = sweep_stale_temp_updates(&std::env::temp_dir(), std::time::SystemTime::now(), STALE_TEMP_UPDATE_AGE);
        for mut stream in listener.incoming().flatten() {
            // Spawn a bounded detached worker per connection so slow network update checks
            // never block `/shell/*` RPCs.
            let mut acquired = false;
            loop {
                let current = active_workers.load(Ordering::Acquire);
                if current >= MAX_BRIDGE_WORKERS {
                    break;
                }
                if active_workers
                    .compare_exchange(current, current + 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    acquired = true;
                    break;
                }
            }
            if !acquired {
                respond(&mut stream, "503 Service Unavailable", &serde_json::json!({ "error": "bridge busy" }));
                continue;
            }
            let guard = WorkerGuard(active_workers.clone());
            let app = app.clone();
            let secret = secret.clone();
            #[cfg(not(feature = "rx7800xt-custom"))]
            let progress = progress.clone();
            #[cfg(not(feature = "rx7800xt-custom"))]
            let staged = staged.clone();
            let _ = std::thread::Builder::new()
                .name("strata-bridge-req".into())
                .spawn(move || {
                    let _guard = guard;
                    #[cfg(not(feature = "rx7800xt-custom"))]
                    handle(stream, &app, &secret, host_port, &progress, &staged);
                    #[cfg(feature = "rx7800xt-custom")]
                    handle(stream, &app, &secret, host_port);
                });
        }
    });
    Some(Bridge { url: format!("http://127.0.0.1:{port}"), token })
}

/// Environment for the App Host: where the bridge is, which app version this is.
#[cfg_attr(target_os = "linux", allow(dead_code))]
pub fn apply_env(cmd: &mut std::process::Command, app: &AppHandle, bridge: Option<&Bridge>) {
    cmd.env("STRATA_APP_VERSION", app.package_info().version.to_string());
    if let Some(bridge) = bridge {
        cmd.env("STRATA_SHELL_BRIDGE", &bridge.url).env("STRATA_SHELL_TOKEN", &bridge.token);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_comparison_needs_every_byte() {
        assert!(same("abc123", "abc123"));
        assert!(!same("abc123", "abc124"));
        assert!(!same("abc123", "abc12"));
        assert!(!same("", "x"));
    }

    #[test]
    fn progress_reports_idle_until_something_starts() {
        let idle = Progress::default().json();
        assert_eq!(idle["state"], "idle");
        let p = Progress { state: "downloading", downloaded: 10, total: 100, version: Some("0.2.0".into()), error: None };
        assert_eq!(p.json()["downloaded"], 10);
        assert_eq!(p.json()["version"], "0.2.0");
    }

    #[test]
    fn only_https_or_loopback_endpoints_may_override_the_configured_one() {
        for (value, ok) in [
            ("https://updates.example.com/latest.json", true),
            ("http://127.0.0.1:19080/app/latest.json", true),
            ("http://localhost:19080/latest.json", true),
            ("http://example.com/latest.json", false),
            ("http://127.0.0.1:80@evil.com/latest.json", false),
            ("http://localhost:80@evil.com/latest.json", false),
            ("file:///etc/passwd", false),
        ] {
            std::env::set_var(ENDPOINT_ENV, value);
            assert_eq!(endpoint_override().is_some(), ok, "{value}");
        }
        std::env::remove_var(ENDPOINT_ENV);
        assert!(endpoint_override().is_none());
    }

    #[test]
    fn install_path_mismatch_normalizes_case_slashes_and_verbatim_prefix() {
        assert!(!install_path_mismatch(
            Some(Path::new(r"\\?\C:\Strata\App\")),
            Some(Path::new(r#""c:/strata/app""#))
        ));
        assert!(install_path_mismatch(
            Some(Path::new(r"C:\Strata\App")),
            Some(Path::new(r"D:\Strata"))
        ));
        assert!(!install_path_mismatch(Some(Path::new(r"C:\Strata\App")), None));
        assert!(!install_path_mismatch(None, Some(Path::new(r"D:\Strata"))));
    }

    #[test]
    fn installer_cli_args_appends_unquoted_d_flag_for_safe_relocated_paths() {
        let temp = Path::new(r"C:\Users\alice\AppData\Local\Temp");
        let lad = Path::new(r"C:\Users\alice\AppData\Local");
        let (base, d_arg) = installer_cli_args(Some(Path::new(r"C:\Strata\My App\")), Some(temp), Some(lad));
        assert_eq!(base, vec!["/P", "/R", "/UPDATE"]);
        assert_eq!(d_arg.as_deref(), Some(r"/D=C:\Strata\My App"));

        // Temp folder, %LOCALAPPDATA%\Strata (user data), and paths with quotes are rejected.
        assert_eq!(installer_cli_args(Some(Path::new(r"C:\Users\alice\AppData\Local\Temp\test")), Some(temp), Some(lad)).1, None);
        assert_eq!(installer_cli_args(Some(Path::new(r"C:\Users\alice\AppData\Local\Strata")), Some(temp), Some(lad)).1, None);
        assert_eq!(installer_cli_args(Some(Path::new(r#"C:\Bad"Dir"#)), Some(temp), Some(lad)).1, None);
    }

    #[test]
    fn custom_profile_env_vars_detects_active_launcher_overrides() {
        std::env::set_var("STRATA_MODELS_DIR", r"C:\Strata\Models");
        let vars = custom_profile_env_vars();
        assert!(vars.iter().any(|v| v == "STRATA_MODELS_DIR"), "{vars:?}");
        std::env::remove_var("STRATA_MODELS_DIR");
    }

    #[test]
    fn nsis_install_section_stops_own_processes_before_extract() {
        let nsi = include_str!("../nsis/installer.nsi");
        let install_start = nsi.find("Section Install").expect("Section Install missing");
        let section = &nsi[install_start..];
        let stop_at = section.find("!insertmacro StrataStopOwnProcesses \"$INSTDIR\"").expect("StrataStopOwnProcesses missing in Section Install");
        let copy_at = section.find("File \"${MAINBINARYSRCPATH}\"").expect("MAINBINARYSRCPATH missing in Section Install");
        assert!(stop_at < copy_at, "StrataStopOwnProcesses must run before extracting files");
    }

    #[test]
    fn stale_temp_update_folders_are_swept_while_fresh_ones_stay() {
        let root = std::env::temp_dir().join(format!("strata-updater-sweep-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let stale = root.join("strata-app-update-0.2.20");
        let fresh = root.join("strata-app-update-0.2.23");
        let unrelated = root.join("other-folder");
        std::fs::create_dir_all(&stale).unwrap();
        std::fs::create_dir_all(&fresh).unwrap();
        std::fs::create_dir_all(&unrelated).unwrap();
        //Simulate `now` 25 hours in the future for `stale`, then test both thresholds.
        let future = std::time::SystemTime::now() + Duration::from_secs(25 * 3600);
        assert_eq!(sweep_stale_temp_updates(&root, std::time::SystemTime::now(), STALE_TEMP_UPDATE_AGE), 0);
        assert!(stale.exists() && fresh.exists());
        assert_eq!(sweep_stale_temp_updates(&root, future, STALE_TEMP_UPDATE_AGE), 2);
        assert!(!stale.exists() && !fresh.exists() && unrelated.exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn unique_update_dir_creates_distinct_non_predictable_folders() {
        let root = std::env::temp_dir().join(format!("strata-updater-uniq-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let d1 = create_unique_update_dir(&root, "0.2.24").expect("first staging dir");
        let d2 = create_unique_update_dir(&root, "0.2.24").expect("second staging dir");
        assert_ne!(d1, d2);
        assert!(d1.is_dir() && d2.is_dir());
        assert!(d1.file_name().and_then(|n| n.to_str()).unwrap_or("").starts_with("strata-app-update-0.2.24-"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
