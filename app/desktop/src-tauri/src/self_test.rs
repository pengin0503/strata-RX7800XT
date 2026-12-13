//! Packaged-artifact self-test (`--self-test[=path]`) for Strata Desktop.
//!
//! Starts the App Host from packaged (or local development) resources, verifies `/api/health`,
//! UI serving, bundled Node runtime, and bundled Control component, then writes a JSON report.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use crate::{
    app_is_contained, apply_runtime_policy, control_dir, hide_console, http_get_body,
    node_binary, packaged_resource_dir, pick_port, resolve_host_dir, ureq_get_ok, wait_for_health,
};

/// Parse `--self-test[=path]`; returns the report path when the flag is present.
pub(crate) fn self_test_path(args: &[String]) -> Option<String> {
    for a in args.iter().skip(1) {
        if a == "--self-test" {
            return Some(
                std::env::temp_dir()
                    .join("strata-desktop-self-test.json")
                    .to_string_lossy()
                    .into_owned(),
            );
        }
        if let Some(rest) = a.strip_prefix("--self-test=") {
            return Some(rest.to_string());
        }
    }
    None
}

/// Run `strata.py --version` on the bundle's own interpreter with a scrubbed environment.
fn control_runs(dir: &Path) -> (bool, String) {
    let python = if cfg!(windows) {
        dir.join("python").join("python.exe")
    } else {
        dir.join("python").join("bin").join("python3")
    };
    let mut cmd = Command::new(&python);
    cmd.arg(dir.join("strata.py"))
        .arg("--version")
        .current_dir(dir)
        .env_remove("PYTHONHOME")
        .env_remove("PYTHONPATH")
        .env_remove("VIRTUAL_ENV")
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("STRATA_NO_ACQUIRE", "1");
    hide_console(&mut cmd);
    match cmd.output() {
        Ok(out) => {
            let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let ok = out.status.success()
                && text.contains("python 3.12")
                && text.contains(&dir.display().to_string());
            (
                ok,
                if text.is_empty() {
                    String::from_utf8_lossy(&out.stderr).trim().to_string()
                } else {
                    text
                },
            )
        }
        Err(e) => (false, format!("could not start {}: {e}", python.display())),
    }
}

/// With an empty component folder Control must say there is no engine and name the explicit command, exit 5,
/// and must not create or fetch anything.
fn control_engine_notice(dir: &Path) -> (bool, String) {
    let python = if cfg!(windows) {
        dir.join("python").join("python.exe")
    } else {
        dir.join("python").join("bin").join("python3")
    };
    let empty = std::env::temp_dir().join(format!("strata-self-test-components-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&empty);
    let mut cmd = Command::new(&python);
    cmd.arg(dir.join("strata.py"))
        .args(["components", "engine", "--backend", "cuda", "--output", "json"])
        .arg("--components-dir")
        .arg(&empty)
        .current_dir(dir)
        .env_remove("PYTHONHOME")
        .env_remove("PYTHONPATH")
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("STRATA_NO_ACQUIRE", "1");
    hide_console(&mut cmd);
    let result = match cmd.output() {
        Ok(out) => {
            let text = String::from_utf8_lossy(&out.stdout).to_string();
            let notice = text.contains("never downloads an engine");
            let created = empty.exists();
            (
                out.status.code() == Some(5) && notice && !created,
                format!("exit {:?}; notice={notice}; folder created={created}", out.status.code()),
            )
        }
        Err(e) => (false, e.to_string()),
    };
    let _ = std::fs::remove_dir_all(&empty);
    result
}

/// Start the host from the packaged resources and report what actually happened.
pub(crate) fn run_self_test(report_path: &str) -> i32 {
    let mut steps: Vec<(String, bool, String)> = Vec::new();
    let mut record = |name: &str, ok: bool, detail: String| {
        steps.push((name.to_string(), ok, detail));
    };

    // Resolve resources the same way the real app does: `Contents/Resources` next to the
    // executable when packaged, the repository layout otherwise.
    let exe = std::env::current_exe().unwrap_or_default();
    let packaged_res = packaged_resource_dir(&exe);

    let res = match packaged_res {
        Some(p) => {
            record("resources-packaged", true, p.display().to_string());
            p
        }
        None => {
            let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            record(
                "resources-packaged",
                false,
                format!("not a packaged layout; using development root {}", dev.display()),
            );
            dev
        }
    };

    let host_dir = resolve_host_dir(&res);
    let entry = host_dir.join("server").join("index.mjs");
    let dist = host_dir.join("dist");
    record("host-entry-present", entry.exists(), entry.display().to_string());
    record("ui-dist-present", dist.join("index.html").exists(), dist.display().to_string());

    let node = match node_binary(&res) {
        Ok(n) => {
            let mut probe = Command::new(&n);
            probe.arg("--version");
            hide_console(&mut probe);
            let version_ok = probe.output().map(|o| o.status.success()).unwrap_or(false);
            record("private-node-runtime", version_ok, n.display().to_string());
            n
        }
        Err(e) => {
            record("private-node-runtime", false, e.clone());
            return write_self_test_report(report_path, steps, &e);
        }
    };

    // Closing must always end what the app started: on Windows the shell sits in a kill-on-close job object.
    if cfg!(windows) {
        record("shell-contained-in-kill-on-close-job", app_is_contained(), "IsProcessInJob".into());
    }

    let port = match pick_port() {
        Ok(p) => p,
        Err(e) => return write_self_test_report(report_path, steps, &e),
    };

    let mut cmd = Command::new(&node);
    cmd.arg(&entry)
        .current_dir(&host_dir)
        .env("STRATA_PORT", port.to_string())
        .env("STRATA_DIST", &dist)
        .env("STRATA_PACKAGED", "1")
        .env("STRATA_REAL_ENGINE", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    apply_runtime_policy(&mut cmd, &res);
    hide_console(&mut cmd);
    let mut child = match cmd.spawn() {
        Ok(c) => {
            record("host-spawned", true, format!("pid {}", c.id()));
            c
        }
        Err(e) => {
            let msg = format!("spawn failed: {e}");
            record("host-spawned", false, msg.clone());
            return write_self_test_report(report_path, steps, &msg);
        }
    };

    let healthy = wait_for_health(port, Duration::from_secs(45), || match child.try_wait() {
        Ok(Some(status)) => Some(format!("exit status {status}")),
        _ => None,
    });
    record(
        "host-healthy",
        healthy.is_ok(),
        match &healthy {
            Ok(()) => format!("http://127.0.0.1:{port}/api/health answered 2xx"),
            Err(e) => e.clone(),
        },
    );

    // The UI must actually be served from the bundle, not merely present on disk.
    let ui_ok = ureq_get_ok(&format!("http://127.0.0.1:{port}/")).unwrap_or(false);
    record("ui-served", ui_ok, format!("http://127.0.0.1:{port}/"));

    // The API the renderer will call must be reachable on the same origin.
    let api_ok = ureq_get_ok(&format!("http://127.0.0.1:{port}/api/health")).unwrap_or(false);
    record("api-reachable-on-same-origin", api_ok, "GET /api/health".into());

    // The bundled Control component: present, runs on its own interpreter, and the host sees it with acquiring forbidden.
    match control_dir(&res) {
        Some(dir) => {
            record("control-component-present", true, dir.display().to_string());
            let (ok, detail) = control_runs(&dir);
            record("control-runs-on-bundled-python", ok, detail);
            let (ok, detail) = control_engine_notice(&dir);
            record("engine-missing-is-a-notice-not-a-download", ok, detail);
        }
        None => record("control-component-present", false, format!("no control component under {}", res.display())),
    }
    let status = http_get_body(&format!("http://127.0.0.1:{port}/api/control/status"));
    let (status_ok, status_detail) = match &status {
        Ok((line, body)) => {
            let parsed: serde_json::Value = serde_json::from_str(body).unwrap_or(serde_json::Value::Null);
            let forbidden = parsed["acquisition"]["forbidden"] == serde_json::Value::Bool(true);
            let control = parsed["control"]["python"].is_string();
            (
                line.contains(" 200") && forbidden && control,
                format!("{line}; acquisition.forbidden={forbidden}; control={control}"),
            )
        }
        Err(e) => (false, e.clone()),
    };
    record("host-sees-control-and-forbids-acquiring", status_ok, status_detail);

    let _ = child.kill();
    let _ = child.wait();

    let msg = if steps.iter().all(|(_, ok, _)| *ok) {
        String::new()
    } else {
        "one or more steps failed".into()
    };
    write_self_test_report(report_path, steps, &msg)
}

/// Write the JSON report and return the process exit code.
fn write_self_test_report(path: &str, steps: Vec<(String, bool, String)>, error: &str) -> i32 {
    let ok = !steps.is_empty() && steps.iter().all(|(_, o, _)| *o);
    let steps_json: Vec<serde_json::Value> = steps
        .iter()
        .map(|(name, ok, detail)| serde_json::json!({ "name": name, "ok": ok, "detail": detail }))
        .collect();
    let report = serde_json::json!({
        "schemaVersion": 1,
        "kind": "strata-desktop-self-test",
        "carrier": "tauri",
        "ok": ok,
        "error": error,
        "steps": steps_json,
    });
    let text = serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".into());
    if let Err(e) = std::fs::write(path, &text) {
        eprintln!("[strata] could not write the self-test report to {path}: {e}");
    }
    println!("{text}");
    if ok { 0 } else { 1 }
}
