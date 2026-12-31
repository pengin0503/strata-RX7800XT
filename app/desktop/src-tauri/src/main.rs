//! Strata Desktop — Tauri shell.
//!
//! The shell is a *carrier*, not an owner. It does exactly three things:
//!
//!   1. finds its bundled resources (the private Node runtime, the App Host, the built UI) and
//!      starts the App Host on a free loopback port;
//!   2. opens one webview window on the host's own origin, so the renderer and the API share an
//!      origin exactly as the browser build does and the supplied UI's relative `/api/...` calls
//!      keep working with no rewrite;
//!   3. stops the host when the app exits, and sees to it that nothing the app started outlives it.
//!
//! One app instance runs at a time (the single-instance plugin): a second launch focuses the window that is
//! already open and starts nothing, so two apps never fight over the `app-N` engine slots. One app can still run
//! several engines (one per GPU, say): the host gives each its own `app-N` profile under Strata Control.
//!
//! Closing ends the engines this app started, on every path:
//!   - a normal exit and the window's X: the host is asked to stop them through Control (drained, then ended), with a
//!     deadline after which the host is ended;
//!   - the shell is killed, crashes, or the user logs off: on Windows the shell owns a kill-on-close Job Object that
//!     contains the host, Control, the owner host, the server and the engine, so they end with it; everywhere the host
//!     watches its parent and each engine's owner is told to follow the host (`--die-with-pid`).
//! Engines the Terminal started are not in any of this and are left alone.
//!
//! Ownership stays where the architecture puts it. The App Host owns the local client API and the
//! engine lifecycle; Strata Control owns components, models, profiles and jobs; DeepSeek Harness
//! owns the agent loop and durable sessions. There is deliberately no second supervisor, no
//! conversation store and no agent loop in this file.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
#[cfg(not(target_os = "linux"))]
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tauri::{Manager, WebviewUrl, WebviewWindowBuilder};

mod updater;
#[cfg(feature = "rx7800xt-custom")]
#[allow(dead_code)]
mod rx7800xt;
mod desktoplog;
mod identity;
mod recovery;
mod shell;
// Plain std, built on every platform so its decisions are tested everywhere; only the Linux window process uses it.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod fontguard;
// The same for the DMA-BUF renderer choice (#5417).
mod renderer_choice;
#[cfg(target_os = "linux")]
mod supervisor;
mod http_client;
mod self_test;
use http_client::{health_answer, http_get_body, http_post, http_request_body, ureq_get, ureq_get_ok};
mod win_job;
use self_test::{run_self_test, self_test_path};
use win_job::{app_is_contained, contain_app};

/// Opens a separate, ordinary operating-system window for one helper. The page
/// owns the data; the shell only gives it a movable native surface on the same
/// trusted loopback origin as the main window.
fn open_helper_window(app: &tauri::AppHandle, port: u16, session_id: &str, helper_id: &str, name: &str) -> Result<(), String> {
    let valid_id = |id: &str| !id.is_empty() && id.len() <= 160 &&
        id.bytes().all(|c| c.is_ascii_alphanumeric() || b"_-.:@".contains(&c));
    if !valid_id(session_id) || !valid_id(helper_id) {
        return Err("The helper window identifier is not valid.".to_string());
    }
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    (session_id, helper_id).hash(&mut hasher);
    let label = format!("helper-{:016x}", hasher.finish());
    if let Some(window) = app.get_webview_window(&label) {
        let _ = window.unminimize(); let _ = window.show(); let _ = window.set_focus();
        return Ok(());
    }
    let title = if name.trim().is_empty() { "Strata helper" } else { name.trim() };
    let mut url: tauri::Url = format!("http://127.0.0.1:{port}/").parse().map_err(|_| "The helper window address is invalid.")?;
    url.query_pairs_mut()
        .append_pair("helperWindow", "1")
        .append_pair("sessionId", session_id)
        .append_pair("helperId", helper_id);
    WebviewWindowBuilder::new(app, label, WebviewUrl::External(url))
        .title(title)
        .inner_size(680.0, 760.0)
        .min_inner_size(420.0, 360.0)
        .build()
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// Opens a reusable floating native window showing live Monitor metrics (#12338).
fn open_monitor_window(app: &tauri::AppHandle, port: u16) -> Result<(), String> {
    const LABEL: &str = "monitor";
    if let Some(window) = app.get_webview_window(LABEL) {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
        return Ok(());
    }
    let mut url: tauri::Url = format!("http://127.0.0.1:{port}/").parse().map_err(|_| "The monitor window address is invalid.")?;
    url.query_pairs_mut().append_pair("monitorWindow", "1");
    WebviewWindowBuilder::new(app, LABEL, WebviewUrl::External(url))
        .title("Strata Monitor")
        .inner_size(560.0, 680.0)
        .min_inner_size(380.0, 420.0)
        .build()
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// The running App Host, kept so it can be stopped on exit.
#[cfg(not(target_os = "linux"))]
struct HostProcess(Mutex<Option<Child>>);

/// The port the App Host bound, so the window (and the frontend) can be pointed at it.
#[cfg(not(target_os = "linux"))]
struct HostPort(Mutex<Option<u16>>);

/// The secret that lets this shell (and nothing else) ask the host for a clean stop.
#[cfg(not(target_os = "linux"))]
struct ShutdownToken(Mutex<Option<String>>);

#[cfg(unix)]
fn fill_os_random(buf: &mut [u8]) -> bool {
    use std::io::Read;
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(buf))
        .is_ok()
}

#[cfg(windows)]
fn fill_os_random(buf: &mut [u8]) -> bool {
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
    #[link(name = "bcrypt")]
    extern "system" {
        fn BCryptGenRandom(
            h_algorithm: *mut core::ffi::c_void,
            pb_buffer: *mut u8,
            cb_buffer: u32,
            dw_flags: u32,
        ) -> i32;
    }
    let Ok(len) = u32::try_from(buf.len()) else {
        return false;
    };
    // SAFETY: `buf` is a valid mutable slice of `len` bytes; NULL algorithm handle with
    // `BCRYPT_USE_SYSTEM_PREFERRED_RNG` uses the OS system-preferred CSPRNG.
    unsafe {
        BCryptGenRandom(
            std::ptr::null_mut(),
            buf.as_mut_ptr(),
            len,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        ) == 0
    }
}

#[cfg(not(any(unix, windows)))]
fn fill_os_random(_buf: &mut [u8]) -> bool {
    false
}

/// 256 random bits as hex from the OS CSPRNG (`/dev/urandom` on Unix, `BCryptGenRandom` on Windows),
/// falling back to `RandomState` only if the OS RNG fails.
pub(crate) fn random_token() -> String {
    use std::fmt::Write as _;
    let mut bytes = [0u8; 32];
    if fill_os_random(&mut bytes) {
        let mut out = String::with_capacity(64);
        for b in bytes {
            let _ = write!(out, "{b:02x}");
        }
        return out;
    }
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let mut out = String::with_capacity(64);
    for i in 0..4u32 {
        let mut h = RandomState::new().build_hasher();
        h.write_u32(i);
        h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
        let _ = write!(out, "{:016x}", h.finish());
    }
    out
}

/// The Control component that ships beside the host (`<resources>/control`): the bundled CPython, the locked
/// wheels, strata_control and the API server. None in a development checkout.
fn control_dir(res: &Path) -> Option<PathBuf> {
    let dir = res.join("control");
    let python = if cfg!(windows) { dir.join("python").join("python.exe") } else { dir.join("python").join("bin").join("python3") };
    if python.exists() && dir.join("strata.py").exists() {
        Some(dir)
    } else {
        None
    }
}

/// Preserve and prepend `$ROCM_PATH/lib` and `$ROCM_PATH/lib64` (falling back to `/opt/rocm`)
/// into `LD_LIBRARY_PATH` so the App Host and spawned `strata-serve` processes always resolve
/// ROCm 10.2 shared libraries on Ubuntu 24.04.5 LTS even inside an AppImage or desktop launcher.
#[cfg(target_os = "linux")]
pub(crate) fn rocm_ld_library_path(rocm_path: Option<&str>, existing_ld: Option<&str>) -> Option<String> {
    let root = Path::new(
        rocm_path
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("/opt/rocm"),
    );
    let mut merged: Vec<String> = Vec::with_capacity(8);
    for sub in ["lib", "lib64"] {
        let dir = root.join(sub);
        if dir.is_dir() {
            let text = dir.to_string_lossy().into_owned();
            if !merged.iter().any(|p| p == &text) {
                merged.push(text);
            }
        }
    }
    if merged.is_empty() {
        return None;
    }
    if let Some(existing) = existing_ld {
        for entry in existing.split(':').filter(|e| !e.is_empty()) {
            if !merged.iter().any(|p| p == entry) {
                merged.push(entry.to_string());
            }
        }
    }
    Some(merged.join(":"))
}

#[cfg(target_os = "linux")]
fn apply_rocm_library_path(cmd: &mut Command) {
    let rocm_path = std::env::var("ROCM_PATH").ok();
    let existing_ld = std::env::var("LD_LIBRARY_PATH").ok();
    if let Some(ld) = rocm_ld_library_path(rocm_path.as_deref(), existing_ld.as_deref()) {
        cmd.env("LD_LIBRARY_PATH", ld);
    }
}

/// What every host start gets, packaged or self-test: acquiring is forbidden, Control is where the bundle put it.
fn apply_runtime_policy(cmd: &mut Command, res: &Path) {
    cmd.env("STRATA_NO_ACQUIRE", "1");
    if let Some(dir) = control_dir(res) {
        cmd.env("STRATA_CONTROL_DIR", dir);
    }
    #[cfg(target_os = "linux")]
    apply_rocm_library_path(cmd);
}

/// Ask the OS for an unused loopback port.
///
/// The port is released before the host binds it, so there is a small race; the host reports a
/// clear "port already in use" error if another process takes it first, and that surfaces in the
/// window instead of failing silently.
fn pick_port() -> Result<u16, String> {
    let listener = TcpListener::bind(("127.0.0.1", 0)).map_err(|e| format!("bind: {e}"))?;
    let port = listener.local_addr().map_err(|e| format!("addr: {e}"))?.port();
    drop(listener);
    Ok(port)
}

/// The port the app prefers. The window's origin is `http://127.0.0.1:<port>`, and the browser storage that holds the
/// theme, text size, language and the chat list belongs to that origin, so a port that changed on every launch lost all
/// of it. The preferred port is fixed; only when something else holds it does the app fall back to a free one (and that
/// launch starts with empty storage, as before).
const PREFERRED_PORT: u16 = 47831;

/// Set when the port the person (or the app) wanted was busy: "busy:<wanted>:<used>" (or "reserved:<wanted>:<used>" when nothing listens on it:
/// the system keeps it back, #7244). The host gets it as STRATA_PORT_NOTICE and tells the
/// person (the chats and settings saved on the page belong to the port, so a different port starts empty) (#3402).
static PORT_NOTICE: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

fn port_conflict_notice(wanted: u16, used: u16, bind_kind: std::io::ErrorKind) -> String {
    match bind_kind {
        // WSAEACCES on Windows Hyper-V / WSL reserved port ranges (#7244): nobody listens on it; skip HTTP connect and holder_of timeouts!
        std::io::ErrorKind::PermissionDenied => shell::reserved_notice(wanted, used),
        std::io::ErrorKind::AddrInUse => {
            // A model started from the Terminal (`strata launch`, port 8080 unless told otherwise) is the usual holder: say so (#6278).
            if health_answer(wanted) == identity::Answer::ModelServer {
                identity::terminal_notice(wanted, used)
            } else if shell::holder_of(wanted) == shell::Holder::Nobody {
                shell::reserved_notice(wanted, used)
            } else {
                shell::busy_notice(wanted, used)
            }
        }
        _ => shell::reserved_notice(wanted, used),
    }
}

fn pick_stable_port() -> Result<u16, String> {
    // The person may have chosen a port in Settings (shell-prefs.json); otherwise the app's usual one.
    let wanted = shell::wanted_port(&shell::read_prefs(), PREFERRED_PORT);
    *PORT_NOTICE.lock().unwrap_or_else(|e| e.into_inner()) = None;
    match TcpListener::bind(("127.0.0.1", wanted)) {
        Ok(listener) => {
            drop(listener);
            Ok(wanted)
        }
        Err(bind_err) => {
            // #7244: the port used the last time this one could not be bound, if it is free now (the page's chats and settings belong to the
            // port, so one fallback port kept across starts keeps them in one place); else a new free one, remembered for the next start.
            let remembered = shell::read_fallback(wanted).filter(|p| TcpListener::bind(("127.0.0.1", *p)).is_ok());
            let used = match remembered {
                Some(port) => port,
                None => {
                    let port = pick_port()?;
                    shell::write_fallback(wanted, port);
                    port
                }
            };
            let notice = port_conflict_notice(wanted, used, bind_err.kind());
            *PORT_NOTICE.lock().unwrap_or_else(|e| e.into_inner()) = Some(notice);
            Ok(used)
        }
    }
}

/// Locate a bundled resource.
///
/// In a packaged `.app` Tauri places `bundle.resources` under `Contents/Resources`. During
/// development they are not copied, so the repository layout is the fallback. Both are tried so
/// `tauri dev` and the packaged bundle behave the same way.
#[cfg(not(target_os = "linux"))]
fn resource_dir(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    if let Ok(dir) = app.path().resource_dir() {
        if dir.join("host").join("server").join("index.mjs").exists() {
            return Ok(plain_path(dir));
        }
    }
    // development: app/desktop/src-tauri -> ../../host  and  ./resources
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    Ok(manifest)
}

/// Tauri returns Windows paths in the verbatim form (`\\?\C:\...`). Node cannot take such a path as
/// its entry script (`EISDIR ... lstat 'C:'`), so the host died at once and the window sat
/// unresponsive until the health wait gave up. Use the ordinary drive (or UNC) form.
#[cfg_attr(target_os = "linux", allow(dead_code))]
fn plain_path(p: PathBuf) -> PathBuf {
    let stripped = {
        let text = p.to_string_lossy();
        if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
            Some(PathBuf::from(format!(r"\\{rest}")))
        } else {
            text.strip_prefix(r"\\?\").map(PathBuf::from)
        }
    };
    stripped.unwrap_or(p)
}

/// File name of the bundled Node runtime: `node.exe` on Windows, `node` elsewhere.
const NODE_EXE: &str = if cfg!(windows) { "node.exe" } else { "node" };

/// Where `tauri dev` finds a Node sidecar prepared next to the checkout (`toolchain/node`).
fn dev_node_candidate(res: &Path) -> PathBuf {
    let root = res.join("..").join("..").join("..").join("toolchain").join("node");
    if cfg!(windows) {
        // the Windows zip has node.exe at the top of the folder, not under bin/
        root.join("node-v24.12.0-win-x64").join("node.exe")
    } else if cfg!(target_os = "macos") {
        let arch = if cfg!(target_arch = "aarch64") { "darwin-arm64" } else { "darwin-x64" };
        root.join(format!("node-v24.12.0-{arch}")).join("bin").join("node")
    } else {
        let arch = if cfg!(target_arch = "aarch64") { "linux-arm64" } else { "linux-x64" };
        root.join(format!("node-v24.12.0-{arch}")).join("bin").join("node")
    }
}

/// Resolve the App Host directory from packaged resources (`<res>/host`) or local repo layout
/// (`app/desktop/src-tauri` -> `../../host`, with legacy `../host` fallback).
pub(crate) fn resolve_host_dir(res: &Path) -> PathBuf {
    let packaged = res.join("host");
    if packaged.join("server").join("index.mjs").exists() {
        return packaged;
    }
    let repo_host = res.join("..").join("..").join("host");
    if repo_host.join("server").join("index.mjs").exists() {
        return repo_host;
    }
    res.join("..").join("host")
}

/// The private Node runtime that ships with the bundle.
pub(crate) fn node_binary(res: &Path) -> Result<PathBuf, String> {
    if let Some(override_bin) = std::env::var_os("STRATA_NODE_BIN").filter(|v| !v.is_empty()) {
        let candidate = PathBuf::from(override_bin);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    let bundled = res.join("node").join(NODE_EXE);
    if bundled.exists() {
        return Ok(bundled);
    }
    // Local build / `tauri dev` checkout where `fetch-node.sh` stages into `src-tauri/resources/node/`.
    let staged = res.join("resources").join("node").join(NODE_EXE);
    if staged.exists() {
        return Ok(staged);
    }
    // development fallback: the sidecar prepared alongside the checkout
    let dev = dev_node_candidate(res);
    if dev.exists() {
        return Ok(dev);
    }
    Err(format!(
        "the bundled Node runtime is missing (looked for {}, {}, and {})",
        bundled.display(),
        staged.display(),
        dev.display()
    ))
}

/// A packaged GUI app must not flash a console window for the host process on Windows.
#[cfg(windows)]
fn hide_console(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(windows))]
fn hide_console(_cmd: &mut Command) {}

/// Fast occupancy check (<0.1 ms) without sending a TCP SYN: if `bind` succeeds, nobody has bound the port yet, avoiding
/// Windows' 500 ms loopback TCP SYN retransmission stall when `connect_timeout` hits an unbound socket.
fn port_is_bound(port: u16) -> bool {
    match TcpListener::bind(("127.0.0.1", port)) {
        Ok(listener) => {
            drop(listener);
            false
        }
        Err(_) => true,
    }
}

/// Wait until the host answers `/api/health`, or give up.
fn wait_for_health(
    port: u16,
    timeout: Duration,
    mut exited: impl FnMut() -> Option<String>,
) -> Result<(), String> {
    use std::borrow::Cow;
    let deadline = Instant::now() + timeout;
    let url = format!("http://127.0.0.1:{port}/api/health");
    let mut last: Cow<'static, str> = Cow::Borrowed("no attempt made");
    while Instant::now() < deadline {
        // A host that already died will never answer: say so now instead of after the timeout.
        if let Some(why) = exited() {
            return Err(format!("the Strata App Host stopped before it became healthy: {why}"));
        }
        if !port_is_bound(port) {
            last = Cow::Borrowed("the host has not bound the port yet");
            std::thread::sleep(Duration::from_millis(15));
            continue;
        }
        // The App Host's own answer only (#6278): the Terminal's model server also answers 200 on /api/health.
        match ureq_get(&url) {
            Ok((status, body)) => match identity::classify_health(&status, &body) {
                identity::Answer::AppHost => return Ok(()),
                identity::Answer::ModelServer => last = Cow::Borrowed("a Strata model server (started from the Terminal) answers on this port, not the App Host"),
                identity::Answer::Other => last = Cow::Borrowed("the host answered with a non-2xx status"),
            },
            Err(e) => last = Cow::Owned(e),
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Err(format!("the Strata App Host did not become healthy at {url}: {last}"))
}

/// The App Host's command, ready to start: the bundled Node runs the host on `port`, serving the built UI, on 127.0.0.1 only.
/// `shutdown_token` is the secret that lets the shell (and nothing else) ask the host for a clean stop.
fn host_command(res: &Path, port: u16, shutdown_token: &str) -> Result<Command, String> {
    let host_dir = resolve_host_dir(res);
    let entry = host_dir.join("server").join("index.mjs");
    if !entry.exists() {
        return Err(format!("the App Host entry is missing at {}", entry.display()));
    }
    let dist = host_dir.join("dist");
    if !dist.exists() {
        return Err(format!(
            "the built UI is missing at {}; run \"npm --prefix host run build\"",
            dist.display()
        ));
    }
    let node = node_binary(res)?;

    let mut cmd = Command::new(&node);
    cmd.arg(&entry)
        .current_dir(&host_dir)
        .env("STRATA_PORT", port.to_string())
        .env("STRATA_DIST", &dist)
        .env("NODE_ENV", "production")
        // U12: a packaged build must have no success path that uses demo responses or demo
        // metrics. `STRATA_PACKAGED` makes the host refuse to simulate; `STRATA_REAL_ENGINE` is set
        // for the same reason, so the monitor reports `none` instead of fabricated numbers.
        .env("STRATA_PACKAGED", "1")
        .env("STRATA_REAL_ENGINE", "1")
        // the host leaves, after stopping what this app started, when this shell is gone (killed, crashed)
        .env("STRATA_EXIT_WITH_PARENT", "1")
        // the host listens on the loopback address only, whatever the caller's environment says
        .env("STRATA_BIND", "127.0.0.1")
        .env("STRATA_SHUTDOWN_TOKEN", shutdown_token)
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    apply_runtime_policy(&mut cmd, res);
    hide_console(&mut cmd);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    if let Some(notice) = PORT_NOTICE.lock().unwrap_or_else(|e| e.into_inner()).as_deref() {
        cmd.env("STRATA_PORT_NOTICE", notice);
    }
    // A user with the Strata API worker on a different port sets this; unset means the worker's
    // documented loopback default.
    if let Ok(url) = std::env::var("STRATA_SERVER_URL") {
        cmd.env("STRATA_SERVER_URL", url);
    }
    Ok(cmd)
}

/// Windows and macOS: start the App Host from inside the app process and return the port it serves on.
#[cfg(not(target_os = "linux"))]
fn start_host(app: &tauri::AppHandle) -> Result<u16, String> {
    let res = resource_dir(app)?;
    let port = pick_stable_port()?;
    let token = random_token();
    let mut cmd = host_command(&res, port, &token)?;
    // This process shows the page in its own window: the host says so at /api/app/mode, and the page then hands a link in an answer to
    // the host, which opens it in the default browser (#5072, #4721). Without it the mode was null and the click called window.open,
    // which the app window ignores. The Linux shell sets the same variable in supervisor.rs.
    cmd.env("STRATA_UI_MODE", "window");
    // The signed app updater (Tauri) is reached by the host through a token-protected loopback bridge.
    let bridge = updater::start(app, random_token(), port);
    updater::apply_env(&mut cmd, app, bridge.as_ref());
    if let Some(st) = app.try_state::<ShutdownToken>() {
        *st.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(token);
    }

    // The host's lines go to the run log (a packaged Windows app has no console, so they were lost before).
    let log = desktoplog::run_log();
    if log.is_some() {
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("could not start the App Host on {}: {e}", Path::new(cmd.get_program()).display()))?;
    let ready_rx = if let Some(log) = log {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        if let Some(out) = child.stdout.take() {
            desktoplog::tee_with_wake(out, "host", false, None, log.clone(), Some(tx));
        }
        if let Some(err) = child.stderr.take() {
            desktoplog::tee(err, "host", true, None, log);
        }
        Some(rx)
    } else {
        None
    };
    if let Some(st) = app.try_state::<HostProcess>() {
        *st.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(child);
    }
    if let Some(st) = app.try_state::<HostPort>() {
        *st.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(port);
    }

    // Give Node ~60 ms to initialize and bind (or wake immediately once it prints its ready line) before probing.
    match ready_rx {
        Some(rx) => {
            let _ = rx.recv_timeout(Duration::from_millis(60));
        }
        None => std::thread::sleep(Duration::from_millis(60)),
    }

    let state_app = app.clone();
    wait_for_health(port, Duration::from_secs(60), move || {
        let state = state_app.try_state::<HostProcess>()?;
        let mut guard = state.0.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_mut().map(|c| c.try_wait()) {
            Some(Ok(Some(status))) => Some(format!("exit status {status}")),
            _ => None,
        }
    })?;
    Ok(port)
}

/// How long the host gets to stop the engines this app started (drain, then end) before it is ended. The host's own
/// deadline is shorter; whatever is still running when the shell exits is ended by the job object / the owners.
const HOST_STOP_SECONDS: u64 = 60;

/// Stop the App Host, and with it the engines this app started.
///
/// The host stops them through Control (profiles `app-N`), then exits. Engines another client started (the
/// Terminal's `strata runtime start`) are not touched. If the host does not finish in time it is ended, and the
/// engines are ended by the job object (Windows) or by their owners following the host (`--die-with-pid`).
#[cfg(not(target_os = "linux"))]
pub(crate) fn stop_host(app: &tauri::AppHandle) {
    let port = app.try_state::<HostPort>().and_then(|s| *s.0.lock().unwrap_or_else(|e| e.into_inner()));
    let token = app.try_state::<ShutdownToken>().and_then(|s| s.0.lock().unwrap_or_else(|e| e.into_inner()).clone());
    if let Some(state) = app.try_state::<HostProcess>() {
        if let Some(mut child) = state.0.lock().unwrap_or_else(|e| e.into_inner()).take() {
            stop_host_child(&mut child, port, token.as_deref());
        }
    }
}

/// End the host at once, without the clean stop (a start that failed: there is nothing to drain).
#[cfg(not(target_os = "linux"))]
fn kill_host(app: &tauri::AppHandle) {
    if let Some(state) = app.try_state::<HostProcess>() {
        if let Some(mut child) = state.0.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Linux: terminate a child's entire process group (`process_group(0)`) with SIGTERM -> brief grace -> SIGKILL,
/// then always reap with `wait()` so neither zombie children nor orphaned `strata-serve` / WebKit processes leak.
#[cfg(target_os = "linux")]
pub(crate) fn terminate_child_process_group(child: &mut Child) {
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }
    let pid = child.id();
    if pid > 1 && pid <= i32::MAX as u32 {
        let pgid = -(pid as libc::pid_t);
        // SAFETY: `pgid` is strictly negative (< -1), targeting only the child's own process group.
        unsafe {
            let _ = libc::kill(pgid, libc::SIGTERM);
        }
        let grace = Instant::now() + Duration::from_millis(500);
        while Instant::now() < grace {
            if let Ok(Some(_)) = child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        unsafe {
            let _ = libc::kill(pgid, libc::SIGKILL);
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// A clean stop first: the host stops, through Control, the engines this app started, then exits. Engines another client
/// started (the Terminal) are not touched. If it does not finish in time the process is ended.
fn stop_host_child(child: &mut Child, port: Option<u16>, token: Option<&str>) {
    if let (Some(port), Some(token)) = (port, token) {
        let _ = http_post(&format!("http://127.0.0.1:{port}/api/control/shutdown"), &[("x-strata-shutdown", token)]);
        let deadline = Instant::now() + Duration::from_secs(HOST_STOP_SECONDS);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    #[cfg(target_os = "linux")]
    terminate_child_process_group(child);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = child.kill();
        let _ = child.wait();
    }
}

/// Where a packaged build keeps `bundle.resources`, found from the executable's own path.
///
/// macOS `.app`: `Contents/MacOS/<exe>` -> `Contents/Resources`. Windows NSIS: next to the exe.
/// Linux deb/AppImage: `<prefix>/bin/<exe>` -> `<prefix>/lib/<productName>`.
fn packaged_resource_dir(exe: &Path) -> Option<PathBuf> {
    let dir = exe.parent()?;
    let mut candidates = vec![dir.to_path_buf()];
    if let Some(up) = dir.parent() {
        candidates.push(up.join("Resources"));
        candidates.push(up.join("lib").join("Strata"));
        candidates.push(up.join("lib").join("strata-desktop"));
    }
    candidates
        .into_iter()
        .find(|p| p.join("host").join("server").join("index.mjs").exists())
}

fn main() {
    // ------------------------------------------------------------------ self-test
    //
    // `Strata.app/Contents/MacOS/strata-desktop --self-test[=path]` starts the App Host from the
    // *packaged resources*, waits for it to answer, checks that it serves the supplied UI, writes a
    // JSON report and exits 0/1. This is what makes the shipped artifact verifiable without a human
    // at the screen — the lesson from the Electron attempt, where a packaged app that never started
    // its host hung with no output at all.
    let args: Vec<String> = std::env::args_os().map(|a| a.to_string_lossy().into_owned()).collect();
    // Windows and macOS: the run log and the panic hook come first, before anything that can fail. A start that goes wrong then leaves a
    // log, a crash file and a message box instead of a process that is gone with 0xc0000409 and nothing else (Linux: supervisor.rs).
    #[cfg(not(target_os = "linux"))]
    desktoplog::init_startup(self_test_path(&args).is_none());
    contain_app();
    #[cfg(target_os = "linux")]
    {
        // WebKitGTK's DMA-BUF renderer shows a blank window on several NVIDIA + Wayland desktops (and some virtual GPUs); the plain
        // renderer always works but paints on the CPU, which made typing and scrolling crawl on a 4K Radeon desktop (#5417). It
        // is chosen only where it is needed (renderer_choice.rs). Anyone who set the variable themselves keeps their choice.
        let session_type = std::env::var("XDG_SESSION_TYPE").ok();
        let wayland_display = std::env::var("WAYLAND_DISPLAY").ok();
        let display = std::env::var("DISPLAY").ok();
        if std::env::var_os("WEBKIT_DISABLE_DMABUF_RENDERER").is_none()
            && renderer_choice::disable_dmabuf_for_session(
                std::path::Path::new("/sys"),
                session_type.as_deref(),
                wayland_display.as_deref(),
                display.as_deref(),
            )
        {
            std::env::set_var("WEBKIT_DISABLE_DMABUF_RENDERER", "1");
        }
    }
    if let Some(path) = self_test_path(&args) {
        let code = run_self_test(&path);
        std::process::exit(code);
    }

    // Linux: this executable is two programs. The shell (no GTK, no WebKit) owns the host and survives a crash of the window; the
    // window process (`--window-child`) only shows the page. See supervisor.rs.
    #[cfg(target_os = "linux")]
    {
        let options = supervisor::parse_args(&args, std::env::var("STRATA_UI").ok().as_deref());
        if !options.window_child {
            std::process::exit(supervisor::run(&options));
        }
        // A window process its shell did not start is the app updater's restart (the shell that owned the window is stopping): start Strata again normally.
        if !supervisor::started_by_shell(std::env::var(supervisor::SHELL_PID_ENV).ok().as_deref(), std::os::unix::process::parent_id()) {
            std::process::exit(supervisor::restart_after_update());
        }
        run_window_process();
    }
    #[cfg(not(target_os = "linux"))]
    run_embedded();
}

/// Windows and macOS: one process owns the host and the window.
#[cfg(not(target_os = "linux"))]
fn run_embedded() {
    let builder = tauri::Builder::default();
    // macOS: WKWebView ends the page's web content process under memory pressure and leaves a blank window; the page is loaded again (#5079).
    #[cfg(target_os = "macos")]
    let builder = builder.on_web_content_process_terminate(|webview| {
        let port = webview.app_handle().try_state::<HostPort>().and_then(|s| *s.0.lock().unwrap_or_else(|e| e.into_inner()));
        let Some(port) = port else { return };
        let failed = webview.url().ok().map(|u| u.to_string());
        let target = webview.clone();
        on_renderer_failure(format!("http://127.0.0.1:{port}"), recovery::Failure::RendererExited, "web content process terminated".to_string(), failed, move |url| {
            if let Ok(url) = url.parse::<tauri::Url>() { let _ = target.navigate(url); }
        });
    });
    let builder = builder
        // First, as the plugin requires: a second launch ends here after telling the running app to show itself.
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            shell::show_main(app);
        }))
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_notification::init());
    #[cfg(not(feature = "rx7800xt-custom"))]
    let builder = builder.plugin(tauri_plugin_updater::Builder::new().build());
    builder
        .manage(HostProcess(Mutex::new(None)))
        .manage(HostPort(Mutex::new(None)))
        .manage(ShutdownToken(Mutex::new(None)))
        .setup(|app| {
            // A way to prove the safety net on a computer where the app starts fine (tests only): a panic at the place a setup error ends in.
            if std::env::var_os("STRATA_DESKTOP_TEST_PANIC").is_some() {
                panic!("STRATA_DESKTOP_TEST_PANIC is set: the app panics on purpose");
            }
            let handle = app.handle().clone();
            // A setup error would become a panic inside Tauri ("Failed to setup app"), and with panic = "abort" a crash with no message.
            // A failed start is reported (log, crash file, message box) and ends the app here instead.
            let port = match start_host(&handle) {
                Ok(port) => port,
                Err(e) => {
                    kill_host(&handle);
                    desktoplog::startup_failed(&e)
                }
            };
            let shell_token = handle.try_state::<ShutdownToken>().and_then(|s| s.0.lock().unwrap_or_else(|e| e.into_inner()).clone()).unwrap_or_default();
            if let Err(e) = open_window(app, port, &shell_token) {
                kill_host(&handle);
                desktoplog::startup_failed(&format!("the Strata window could not be opened: {e}"))
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            // "Minimise to tray" (Settings, off by default): closing the main window hides it and keeps Strata running in the tray; Quit in the
            // tray menu ends it (#3477). If no tray could be made the window closes as before.
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                if window.label() == "main" {
                    let prefs = shell::read_prefs();
                    if prefs.tray {
                        api.prevent_close();
                        shell::hide_to_tray(window.app_handle(), &prefs.language);
                        if !shell::tray_exists(window.app_handle()) {
                            let _ = window.destroy();
                        }
                    }
                }
            }
            // Helper windows are independent reading surfaces. Closing one must
            // never end the app host or the conversation it is showing.
            if window.label() == "main" && matches!(event, tauri::WindowEvent::Destroyed) {
                stop_host(window.app_handle());
                window.app_handle().exit(0);
            }
        })
        .build(tauri::generate_context!())
        .unwrap_or_else(|e| desktoplog::startup_failed(&format!("the Strata application could not be built: {e}")))
        .run(|app, event| {
            if let tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit = event {
                stop_host(app);
            }
        });
}

/// Whether the window opens with the browser developer tools available (#5408): only when STRATA_DEVTOOLS is 1. A debug build has them anyway;
/// a release build has them compiled in (Cargo.toml) but off, so the packaged window behaves as it always did unless someone asks.
fn devtools_wanted(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// The one window, on the host's own origin so the page and its API share an origin exactly as the browser build does.
#[cfg_attr(windows, allow(unused_variables))]
fn open_window(app: &tauri::App, port: u16, shell_token: &str) -> Result<(), Box<dyn std::error::Error>> {
    let origin = format!("http://127.0.0.1:{port}");
    let url = origin.parse().map_err(|e| format!("invalid loopback URL {origin}: {e}"))?;
    let builder = WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url)).title("Strata").inner_size(1440.0, 920.0).min_inner_size(900.0, 600.0)
        .devtools(devtools_wanted(std::env::var("STRATA_DEVTOOLS").ok().as_deref()));
    // Dropping pictures on the chat (QA report 1, item 4). Windows: the shell's own file-drop handler is off, because with it on the system hands
    // the dropped file to the shell and the page never sees it; with it off the page gets ordinary drag and drop events (app/host DropZone), as
    // in a browser. Linux and macOS: the page gets the drag events but WebKit gives it no files, so the handler stays on and the shell passes the
    // drop on (see drop_script and hand_over_drop below).
    #[cfg(windows)]
    let builder = builder.disable_drag_drop_handler();
    // WebKitGTK (2.50 to 2.52 at least) dereferences a null pointer in AcceleratedBackingStore::update in its UI process when a page calls
    // document.startViewTransition (the web process asks the UI process to enter accelerated compositing, and the backing store is not
    // there). The page itself does not call it on that engine (app/host/src/lib/router.ts), and this line keeps any other script from doing
    // it either: the API is simply absent, as in older WebKit versions.
    #[cfg(target_os = "linux")]
    let builder = builder.initialization_script(
        "try { Object.defineProperty(Document.prototype, 'startViewTransition', { value: undefined, configurable: true, writable: true }); } catch (e) {}",
    );
    #[cfg_attr(windows, allow(unused_variables))]
    let window = builder.build()?;
    #[cfg(target_os = "macos")]
    {
        let target = window.clone();
        let token = shell_token.to_string();
        window.on_webview_event(move |event| {
            if let tauri::WebviewEvent::DragDrop(drag) = event {
                match drag {
                    tauri::DragDropEvent::Enter { .. } => { let _ = target.eval(&drag_script("enter")); }
                    tauri::DragDropEvent::Leave => { let _ = target.eval(&drag_script("leave")); }
                    tauri::DragDropEvent::Drop { paths, .. } => {
                        let _ = target.eval(&drag_script("leave"));
                        let paths: Vec<String> = paths.iter().map(|p| p.to_string_lossy().into_owned()).collect();
                        hand_over_drop(target.clone(), port, token.clone(), paths);
                    }
                    _ => {}
                }
            }
        });
    }
    #[cfg(target_os = "linux")]
    hook_linux_drops(&window, port, shell_token);
    #[cfg(windows)]
    hook_renderer_failures(&window, port);
    Ok(())
}

/// Milliseconds since the first failure report or window (a clock that only goes forward, for the recovery limit).
#[cfg(not(target_os = "linux"))]
fn uptime_ms() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    u64::try_from(START.get_or_init(Instant::now).elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// The page's renderer is gone (#5079). Writes it to the run log, and, when the window needs the page again, loads it again through
/// `navigate` after a short wait: the same screen with `?recovery=1` the first time (the page then starts with the sidebar previews
/// closed once), the home screen the second time, and nothing after two in two minutes. The chats are the host's and are not touched.
#[cfg(not(target_os = "linux"))]
fn on_renderer_failure(origin: String, failure: recovery::Failure, detail: String, failed: Option<String>, navigate: impl FnOnce(String) + Send + 'static) {
    static GUARD: Mutex<recovery::Guard> = Mutex::new(recovery::Guard::new());
    let say = |text: &str| { if let Some(log) = desktoplog::run_log() { log.line("shell", text); } };
    say(&format!("the page's {} ({detail}); it was showing {}", failure.name(), failed.as_deref().unwrap_or("an unknown address")));
    let mut guard = GUARD.lock().unwrap_or_else(|e| e.into_inner());
    let plan = recovery::plan(&mut guard, uptime_ms(), &origin, failure, failed.as_deref());
    drop(guard);
    match plan {
        recovery::Plan::Ignore => {}
        recovery::Plan::Stop => say("the page's renderer failed again within two minutes of two recoveries; the window is left as it is (Reload in the page loads it again)"),
        recovery::Plan::Reload { attempt, url } => {
            say(&format!("loading the page again (recovery {attempt}): {url}"));
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(recovery::RELOAD_DELAY_MS));
                navigate(url);
            });
        }
    }
}

/// Windows: WebView2 tells the shell when a process of the page fails; the page's renderer dying is recovered by on_renderer_failure.
#[cfg(windows)]
fn hook_renderer_failures(window: &tauri::WebviewWindow, port: u16) {
    use webview2_com::Microsoft::Web::WebView2::Win32::{ICoreWebView2ProcessFailedEventArgs2, COREWEBVIEW2_PROCESS_FAILED_KIND};
    use webview2_com::{take_pwstr, ProcessFailedEventHandler};
    use windows_core::{Interface, PWSTR};
    let target = window.clone();
    let origin = format!("http://127.0.0.1:{port}");
    let _ = window.with_webview(move |platform| unsafe {
        let Ok(core) = platform.controller().CoreWebView2() else { return };
        let handler = ProcessFailedEventHandler::create(Box::new(move |sender, args| {
            let Some(args) = args else { return Ok(()) };
            let mut kind = COREWEBVIEW2_PROCESS_FAILED_KIND::default();
            args.ProcessFailedKind(&mut kind)?;
            let mut detail = format!("kind {}", kind.0);
            if let Ok(more) = args.cast::<ICoreWebView2ProcessFailedEventArgs2>() {
                let mut reason = Default::default();
                let mut exit_code = 0i32;
                if more.Reason(&mut reason).is_ok() { detail = format!("{detail}, reason {}", recovery::reason_name(reason.0)); }
                if more.ExitCode(&mut exit_code).is_ok() { detail = format!("{detail}, exit code {exit_code:#x}"); }
            }
            let failed = sender.and_then(|view| {
                let mut source = PWSTR::null();
                view.Source(&mut source).ok()?;
                Some(take_pwstr(source))
            });
            let window = target.clone();
            on_renderer_failure(origin.clone(), recovery::Failure::from_webview2(kind.0), detail, failed, move |url| {
                if let Ok(url) = url.parse::<tauri::Url>() { let _ = window.navigate(url); }
            });
            Ok(())
        }));
        let mut token = 0i64;
        let _ = core.add_ProcessFailed(&handler, &mut token);
    });
}

/// A file:// address from a drag, as a path (percent-escapes decoded); anything else (http, mailto, text) is not a dropped file.
#[cfg_attr(windows, allow(dead_code))]
fn file_uri_to_path(uri: &str) -> Option<String> {
    let rest = uri.trim().strip_prefix("file://")?;
    // file://host/path: only an empty or local host is a file on this computer
    let rest = match rest.find('/') { Some(0) => rest, Some(i) if rest[..i].eq_ignore_ascii_case("localhost") => &rest[i..], _ => return None };
    let bytes = rest.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Some(v) = std::str::from_utf8(&bytes[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok()) { out.push(v); i += 3; continue; }
        }
        out.push(bytes[i]);
        i += 1;
    }
    let path = String::from_utf8(out).ok()?;
    if path.contains('\0') { None } else { Some(path) }
}

/// Linux: WebKitGTK 2.52 gives the page a file drag without the files, and the window library's own drop handler never sees one, so the
/// shell reads the drop itself from the GTK drag signals of the page widget: the file:// addresses arrive with the drag data, the drop hands
/// them to the host exactly as the other systems do (hand_over_drop), and the page shows its drop box meanwhile (QA, drop on the chat).
#[cfg(target_os = "linux")]
fn hook_linux_drops(window: &tauri::WebviewWindow, port: u16, token: &str) {
    use gtk::prelude::*;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    let target = window.clone();
    let token = token.to_string();
    let _ = window.with_webview(move |platform| {
        let view = platform.inner();
        let paths: Rc<RefCell<Vec<String>>> = Rc::new(RefCell::new(Vec::new()));
        let hovering = Rc::new(Cell::new(false));
        let generation = Rc::new(Cell::new(0u32));
        {
            let (paths, hovering, generation, target) = (paths.clone(), hovering.clone(), generation.clone(), target.clone());
            view.connect_drag_data_received(move |_, _, _, _, data, _, _| {
                let list: Vec<String> = data.uris().iter().filter_map(|u| file_uri_to_path(u.as_str())).collect();
                if list.is_empty() { return; }
                if let Ok(mut guard) = paths.try_borrow_mut() {
                    *guard = list;
                } else {
                    return;
                }
                generation.set(generation.get().wrapping_add(1));
                if !hovering.replace(true) { let _ = target.eval(&drag_script("enter")); }
            });
        }
        {
            // WebKit only accepts a drag when the page says so, and the page is not given the files: once the addresses of a file drag are known,
            // the shell accepts it (as a copy) itself, so GTK goes on to deliver the drop.
            let paths = paths.clone();
            view.connect_drag_motion(move |_, ctx, _, _, time| {
                if paths.try_borrow().map(|p| p.is_empty()).unwrap_or(true) { return false; }
                ctx.drag_status(gtk::gdk::DragAction::COPY, time);
                true
            });
        }
        {
            let (paths, hovering, generation, target) = (paths.clone(), hovering.clone(), generation.clone(), target.clone());
            let token = token.clone();
            view.connect_drag_drop(move |_, ctx, _, _, time| {
                generation.set(generation.get().wrapping_add(1));
                let list = match paths.try_borrow_mut() {
                    Ok(mut guard) => std::mem::take(&mut *guard),
                    Err(_) => return false,
                };
                if list.is_empty() { return false; }   // not a file: the page deals with it
                hovering.set(false);
                ctx.drop_finish(true, time);
                let _ = target.eval(&drag_script("leave"));
                hand_over_drop(target.clone(), port, token.clone(), list);
                true
            });
        }
        {
            let (paths, hovering, target, token) = (paths.clone(), hovering.clone(), target.clone(), token.clone());
            view.connect_drag_leave(move |widget, _, _| {
                // On Wayland, GTK pointer button masks during drag are unreliable; do not treat
                // drag_leave as a drop when WAYLAND_DISPLAY is non-empty.
                if std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty()) {
                    return;
                }
                // WebKit's own handling of a drop never reaches this widget's drop signal, but GTK does say "leave" at the moment of the drop:
                // a leave with every mouse button already up (and a file drag known) is the drop. A leave with the button still down is the
                // pointer going out of the window.
                let has_paths = paths.try_borrow().map(|p| !p.is_empty()).unwrap_or(false);
                if hovering.get() && has_paths && pointer_buttons_up(widget) {
                    let list = match paths.try_borrow_mut() {
                        Ok(mut guard) => std::mem::take(&mut *guard),
                        Err(_) => return,
                    };
                    if list.is_empty() { return; }
                    hovering.set(false);
                    let _ = target.eval(&drag_script("leave"));
                    hand_over_drop(target.clone(), port, token.clone(), list);
                }
            });
        }
        view.connect_drag_leave(move |_, _, _| {
            // only a leave that nothing follows ends the drag (a drop is handled above and clears the state)
            let seen = generation.get();
            let (paths, hovering, generation, target) = (paths.clone(), hovering.clone(), generation.clone(), target.clone());
            gtk::glib::idle_add_local_once(move || {
                if generation.get() == seen && hovering.replace(false) {
                    if let Ok(mut guard) = paths.try_borrow_mut() {
                        guard.clear();
                    }
                    let _ = target.eval(&drag_script("leave"));
                }
            });
        });
    });
}

/// True when no mouse button is held down (GTK drag drop: the button is already up when the drop arrives).
#[cfg(target_os = "linux")]
fn pointer_buttons_up(widget: &webkit2gtk::WebView) -> bool {
    use gtk::prelude::*;
    let Some(window) = widget.window() else { return false };
    let Some(pointer) = gtk::gdk::Display::default().and_then(|d| d.default_seat()).and_then(|s| s.pointer()) else { return false };
    let (_, _, _, mask) = window.device_position(&pointer);
    !mask.intersects(gtk::gdk::ModifierType::BUTTON1_MASK | gtk::gdk::ModifierType::BUTTON2_MASK | gtk::gdk::ModifierType::BUTTON3_MASK)
}

/// The script that tells the page a file drag is over the window (`state` is "enter" or "leave"); the page shows its drop box (app/host DropZone).
#[cfg_attr(windows, allow(dead_code))]
fn drag_script(state: &str) -> String {
    format!("window.dispatchEvent(new CustomEvent('strata:native-drag', {{ detail: '{state}' }}));")
}

/// The script that tells the page which dropped files the host holds for it (`files_json` is the host's own JSON array of { id, name, type, size }).
#[cfg_attr(windows, allow(dead_code))]
fn drop_script(files_json: &str) -> String {
    format!("window.dispatchEvent(new CustomEvent('strata:native-drop', {{ detail: {files_json} }}));")
}

/// The files of one drop, by path, to the host (which reads them and keeps each for the page to fetch once); then the page is told.
/// Off the window's own thread, so the window never waits for a big picture to be read.
#[cfg(not(windows))]
fn hand_over_drop(window: tauri::WebviewWindow, port: u16, token: String, paths: Vec<String>) {
    std::thread::spawn(move || {
        let body = serde_json::json!({ "paths": paths }).to_string();
        let answer = http_request_body(
            "POST",
            &format!("http://127.0.0.1:{port}/api/app/drop"),
            &[("x-strata-shutdown", token.as_str()), ("content-type", "application/json")],
            Some(&body),
        );
        let files = match answer {
            Ok((status, text)) if status.contains(" 200") => serde_json::from_str::<serde_json::Value>(&text).ok().and_then(|mut v| v.get_mut("files").map(serde_json::Value::take)),
            Ok((status, _)) => { eprintln!("[strata] the host did not take the dropped files: {status}"); None }
            Err(e) => { eprintln!("[strata] the dropped files could not be handed to the host: {e}"); None }
        };
        let json = files.map(|f| f.to_string()).unwrap_or_else(|| "[]".to_string());
        let _ = window.eval(&drop_script(&json));
    });
}

/// Linux window process: shows the page of the host the shell started and registers the app updater with it. It starts no host and
/// stops nothing: when the window closes it just exits, and the shell stops the host. If WebKit crashes this process, only this
/// process dies; the shell moves to browser mode.
#[cfg(target_os = "linux")]
fn run_window_process() -> ! {
    let port: u16 = std::env::var("STRATA_WINDOW_PORT").ok().and_then(|v| v.parse().ok()).unwrap_or(PREFERRED_PORT);
    let token = std::env::var("STRATA_SHUTDOWN_TOKEN").unwrap_or_default();
    // A way to prove the safety net on a computer where the window works (tests only): this process dies the way a WebKit crash does.
    if std::env::var_os("STRATA_WINDOW_TEST_CRASH").is_some() {
        eprintln!("[strata] STRATA_WINDOW_TEST_CRASH is set: the window process aborts on purpose.");
        std::process::abort();
    }
    // WebKitGTK aborts while it draws a COLRv1 colour emoji font (fontguard.rs, #4533): this process is told to leave that font out. Only this
    // process, and before WebKit starts its own: the host, the engine and the agent keep the fonts the person chose.
    {
        let env = |k: &str| std::env::var(k).ok();
        let dirs = fontguard::font_dirs(&env);
        if let Some(conf) = fontguard::config_for(&env, &desktoplog::data_dir().join("fonts"), &dirs, Path::new(fontguard::SYSTEM_CONFIG)) {
            std::env::set_var("FONTCONFIG_FILE", conf);
        }
    }
    // The shell is this process's parent: when it is gone (killed, crashed, logged off) the window goes too.
    let parent = std::os::unix::process::parent_id();
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_secs(1));
        if std::os::unix::process::parent_id() != parent {
            std::process::exit(0);
        }
    });
    let builder = tauri::Builder::default()
        // First, as the plugin requires: a second window process ends here after telling the open window to show itself.
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(window) = tauri::Manager::get_webview_window(app, "main") {
                let _ = window.unminimize();
                let _ = window.show();
                let _ = window.set_focus();
            }
        }))
        .plugin(tauri_plugin_shell::init());
    #[cfg(not(feature = "rx7800xt-custom"))]
    let builder = builder.plugin(tauri_plugin_updater::Builder::new().build());
    builder
        .setup(move |app| {
            // The signed app updater (Tauri) is reached by the host through a token-protected loopback bridge; tell the host off the GTK main thread.
            let bridge_token = random_token();
            if let Some(bridge) = updater::start(app.handle(), bridge_token, port) {
                let body = serde_json::json!({ "bridge": { "url": bridge.url, "token": bridge.token } }).to_string();
                let reg_token = token.clone();
                std::thread::spawn(move || {
                    if let Err(e) = http_request_body(
                        "POST",
                        &format!("http://127.0.0.1:{port}/api/control/ui"),
                        &[("x-strata-shutdown", reg_token.as_str()), ("content-type", "application/json")],
                        Some(&body),
                    ) {
                        eprintln!("[strata] the app updater could not be registered with the host: {e}");
                    }
                });
            }
            open_window(app, port, &token)?;
            if shell::read_prefs().start_minimized || std::env::var("STRATA_START_MINIMIZED").as_deref() == Ok("1") {
                if let Some(window) = app.get_webview_window("main") {
                    let _ = window.minimize();
                }
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if window.label() == "main" && matches!(event, tauri::WindowEvent::Destroyed) {
                window.app_handle().exit(0);
            }
        })
        .build(tauri::generate_context!())
        .unwrap_or_else(|e| {
            eprintln!("[strata] error while building the Strata application: {e}");
            std::process::exit(1);
        })
        .run(|_app, _event| {});
    std::process::exit(0)
}

#[cfg(test)]
mod main_tests;
