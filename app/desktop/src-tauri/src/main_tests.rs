use super::*;

#[test]
fn developer_tools_are_off_unless_asked_for() {
    assert!(!devtools_wanted(None));
    for off in ["", "0", "true", "yes", "on", "11"] {
        assert!(!devtools_wanted(Some(off)), "{off}");
    }
    assert!(devtools_wanted(Some("1")));
    assert!(devtools_wanted(Some(" 1 ")));
}

#[test]
fn dropped_file_addresses_become_paths_and_nothing_else_does() {
    assert_eq!(
        file_uri_to_path("file:///home/me/My%20Pictures/a%2Bb.png").as_deref(),
        Some("/home/me/My Pictures/a+b.png")
    );
    assert_eq!(file_uri_to_path("file://localhost/tmp/x.txt").as_deref(), Some("/tmp/x.txt"));
    assert_eq!(
        file_uri_to_path("  file:///tmp/%C4%8C.txt\r\n").as_deref(),
        Some("/tmp/\u{10C}.txt")
    );
    for bad in [
        "http://example.com/a.png",
        "file://otherhost/tmp/x",
        "mailto:a@b.c",
        "/tmp/plain",
        "file://",
        "file:///tmp/a%00b",
    ] {
        assert_eq!(file_uri_to_path(bad), None, "{bad}");
    }
    assert_eq!(file_uri_to_path("file:///100%").as_deref(), Some("/100%"));
}

#[test]
fn the_scripts_the_shell_sends_the_page_for_a_file_drop() {
    assert_eq!(
        drag_script("enter"),
        "window.dispatchEvent(new CustomEvent('strata:native-drag', { detail: 'enter' }));"
    );
    let files = r#"[{"id":"a","name":"x.png","type":"image/png","size":3}]"#;
    let script = drop_script(files);
    assert!(script.starts_with("window.dispatchEvent(new CustomEvent('strata:native-drop', { detail: [{"));
    assert!(script.contains("x.png") && script.ends_with("}));"));
}

/// A loopback server that answers every request with `body` as a 200 (what a Strata model server or the App Host does on /api/health).
fn answer_with(body: &'static str) -> u16 {
    use std::io::{Read, Write};
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
                .as_bytes(),
            );
        }
    });
    port
}

#[test]
fn a_terminal_model_server_on_the_port_is_not_taken_for_the_host() {
    // #6278: `strata launch`'s server answers 200 on /api/health too; only the App Host's own answer counts.
    let server = answer_with(r#"{"status": "ok", "model": "swift-1.5-iq3_xxs", "api_key": true, "service": "strata"}"#);
    assert_eq!(health_answer(server), identity::Answer::ModelServer);
    assert!(wait_for_health(server, Duration::from_millis(600), || None).is_err());
    let host = answer_with(r#"{"ok":true,"uptimeSec":2,"backend":"none","engine":null,"clients":0}"#);
    assert_eq!(health_answer(host), identity::Answer::AppHost);
    assert!(wait_for_health(host, Duration::from_secs(5), || None).is_ok());
}

#[test]
fn the_window_origin_is_stable_unless_the_port_is_taken() {
    // free (or already ours from a previous run): the same port every launch, so browser storage survives a restart
    let first = pick_stable_port().unwrap();
    let second = pick_stable_port().unwrap();
    if first == PREFERRED_PORT {
        // (when another program already holds the preferred port, as an installed Strata does on a dev PC, every call falls back to a fresh port)
        assert_eq!(first, second);
    }
    // held by another program: a different free port, not a failure
    if first == PREFERRED_PORT {
        let held = TcpListener::bind(("127.0.0.1", PREFERRED_PORT)).unwrap();
        let fallback = pick_stable_port().unwrap();
        assert_ne!(fallback, PREFERRED_PORT);
        drop(held);
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("strata-desktop-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn bundled_node_uses_the_platform_file_name() {
    let res = scratch("node");
    assert!(node_binary(&res).is_err());
    let dir = res.join("node");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(NODE_EXE), b"").unwrap();
    assert_eq!(node_binary(&res).unwrap(), dir.join(NODE_EXE));
    assert_eq!(NODE_EXE, if cfg!(windows) { "node.exe" } else { "node" });
    let _ = std::fs::remove_dir_all(&res);
}

#[test]
fn local_repo_layout_resolves_app_host_and_staged_resources_node() {
    let root = scratch("local-layout");
    let src_tauri = root.join("app").join("desktop").join("src-tauri");
    let host_server = root.join("app").join("host").join("server");
    let staged_node = src_tauri.join("resources").join("node");
    std::fs::create_dir_all(&host_server).unwrap();
    std::fs::write(host_server.join("index.mjs"), b"").unwrap();
    std::fs::create_dir_all(&staged_node).unwrap();
    std::fs::write(staged_node.join(NODE_EXE), b"").unwrap();

    assert_eq!(resolve_host_dir(&src_tauri), src_tauri.join("..").join("..").join("host"));
    assert_eq!(node_binary(&src_tauri).unwrap(), staged_node.join(NODE_EXE));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn verbatim_windows_paths_are_made_plain() {
    assert_eq!(plain_path(PathBuf::from(r"\\?\C:\a\b")), PathBuf::from(r"C:\a\b"));
    assert_eq!(
        plain_path(PathBuf::from(r"\\?\UNC\srv\share\x")),
        PathBuf::from(r"\\srv\share\x")
    );
    assert_eq!(plain_path(PathBuf::from("/usr/lib/Strata")), PathBuf::from("/usr/lib/Strata"));
}

#[test]
fn control_is_found_only_when_whole() {
    let res = scratch("control");
    assert!(control_dir(&res).is_none());
    let dir = res.join("control");
    let py = if cfg!(windows) {
        dir.join("python").join("python.exe")
    } else {
        dir.join("python").join("bin").join("python3")
    };
    std::fs::create_dir_all(py.parent().unwrap()).unwrap();
    std::fs::write(&py, b"").unwrap();
    assert!(control_dir(&res).is_none(), "no strata.py yet");
    std::fs::write(dir.join("strata.py"), b"").unwrap();
    assert_eq!(control_dir(&res), Some(dir));
    let _ = std::fs::remove_dir_all(&res);
}

#[cfg(windows)]
#[test]
fn a_process_in_the_job_ends_when_the_job_is_closed() {
    use std::os::windows::io::AsRawHandle;
    let job = win_job::job::Job::kill_on_close().expect("a job object");
    let mut child = Command::new("ping")
        .args(["-n", "120", "127.0.0.1"])
        .stdout(Stdio::null())
        .spawn()
        .expect("ping");
    assert!(job.assign_raw(child.as_raw_handle() as *mut std::ffi::c_void), "the child joins the job");
    assert!(child.try_wait().unwrap().is_none(), "it runs while the job is open");
    drop(job); // what the system does when the app ends, by any route
    let deadline = Instant::now() + Duration::from_secs(10);
    while child.try_wait().unwrap().is_none() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    let ended = child.try_wait().unwrap().is_some();
    if !ended {
        let _ = child.kill();
    }
    assert!(ended, "closing the job must end its processes");
}

#[test]
fn the_shells_wait_for_the_host_exceeds_the_hosts_own_deadline_and_stays_bounded() {
    // the host ends itself after 45 s (server/index.mjs); the shell must wait longer than that, but not for ever
    assert!(HOST_STOP_SECONDS > 45 && HOST_STOP_SECONDS <= 90);
}

#[test]
fn shutdown_tokens_are_long_and_different() {
    let (a, b) = (random_token(), random_token());
    assert_eq!(a.len(), 64);
    assert_ne!(a, b);
    assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
}

#[test]
fn a_bare_node_is_not_taken_for_the_windows_runtime() {
    if !cfg!(windows) {
        return;
    }
    let res = scratch("bare");
    let dir = res.join("node");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("node"), b"").unwrap();
    assert!(node_binary(&res).is_err());
    let _ = std::fs::remove_dir_all(&res);
}

#[test]
fn packaged_resources_are_found_for_each_platform_layout() {
    let root = scratch("layout");
    for (exe_rel, res_rel) in [
        ("Contents/MacOS/strata-desktop", "Contents/Resources"),
        ("install/strata-desktop.exe", "install"),
        ("usr/bin/strata-desktop", "usr/lib/Strata"),
    ] {
        let exe = root.join(exe_rel);
        let res = root.join(res_rel);
        assert!(packaged_resource_dir(&exe).is_none(), "{exe_rel}");
        let server = res.join("host").join("server");
        std::fs::create_dir_all(&server).unwrap();
        std::fs::write(server.join("index.mjs"), b"").unwrap();
        assert_eq!(packaged_resource_dir(&exe), Some(res), "{exe_rel}");
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn the_host_command_listens_on_loopback_only_and_carries_the_shutdown_secret() {
    let res = scratch("hostcmd");
    let server = res.join("host").join("server");
    std::fs::create_dir_all(&server).unwrap();
    std::fs::write(server.join("index.mjs"), b"").unwrap();
    std::fs::create_dir_all(res.join("host").join("dist")).unwrap();
    std::fs::create_dir_all(res.join("node")).unwrap();
    std::fs::write(res.join("node").join(NODE_EXE), b"").unwrap();
    // a caller's environment must not widen the bind address: the command sets it itself
    std::env::set_var("STRATA_BIND", "0.0.0.0");
    let cmd = host_command(&res, 47831, "s3cret").expect("a host command");
    std::env::remove_var("STRATA_BIND");
    let env: std::collections::HashMap<String, String> = cmd
        .get_envs()
        .filter_map(|(k, v)| Some((k.to_string_lossy().into_owned(), v?.to_string_lossy().into_owned())))
        .collect();
    assert_eq!(env.get("STRATA_BIND").map(String::as_str), Some("127.0.0.1"));
    assert_eq!(env.get("STRATA_PORT").map(String::as_str), Some("47831"));
    assert_eq!(env.get("STRATA_SHUTDOWN_TOKEN").map(String::as_str), Some("s3cret"));
    assert_eq!(env.get("STRATA_PACKAGED").map(String::as_str), Some("1"));
    assert_eq!(env.get("STRATA_NO_ACQUIRE").map(String::as_str), Some("1"));
    assert!(env.get("STRATA_DIST").unwrap().ends_with("dist"));
    // a layout without the built UI or the host is refused in plain words
    assert!(host_command(&scratch("empty"), 1, "x").unwrap_err().contains("App Host entry is missing"));
    let _ = std::fs::remove_dir_all(&res);
}

#[test]
fn permission_denied_port_skips_tcp_probes_and_fast_occupancy_check_works() {
    let t0 = Instant::now();
    let notice = port_conflict_notice(47831, 51234, std::io::ErrorKind::PermissionDenied);
    assert_eq!(notice, "reserved:47831:51234");
    assert!(t0.elapsed() < Duration::from_millis(20));

    let held = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = held.local_addr().unwrap().port();
    assert!(port_is_bound(port));
    drop(held);
    assert!(!port_is_bound(port));
}
