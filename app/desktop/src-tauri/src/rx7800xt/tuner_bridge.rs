#![cfg(feature = "rx7800xt-custom")]

//! SDMA-safe shutdown decision logic and 15-minute auto-tuner CLI argument builder.

use std::fmt;
use std::path::{Path, PathBuf};

pub const SDMA_DRAIN_TIMEOUT_MS: u64 = 4_500;
pub const SHUTDOWN_ENDPOINT: &str = "/api/control/shutdown";
pub const DEFAULT_TUNE_MINUTES: u16 = 15;
pub const MIN_TUNE_MINUTES: u16 = 5;
pub const MAX_TUNE_MINUTES: u16 = 60;
pub const TUNER_SCRIPT_REL_PATH: &str = "tools/strata_tune.py";
pub const STOP_REQUESTED_FLAG: &str = "STOP_REQUESTED.flag";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SdmaShutdownState {
    pub sdma_inflight: u32,
    pub elapsed_ms: u64,
    pub shutdown_requested: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdmaShutdownAction {
    RequestShutdown { endpoint: &'static str },
    WaitDrain { remaining_ms: u64, inflight: u32 },
    SafeToExit,
    ForceExitWithWarning { inflight: u32, elapsed_ms: u64 },
}

pub const fn evaluate_sdma_shutdown(state: SdmaShutdownState) -> SdmaShutdownAction {
    if !state.shutdown_requested {
        return SdmaShutdownAction::RequestShutdown {
            endpoint: SHUTDOWN_ENDPOINT,
        };
    }
    if state.sdma_inflight == 0 {
        return SdmaShutdownAction::SafeToExit;
    }
    if state.elapsed_ms < SDMA_DRAIN_TIMEOUT_MS {
        return SdmaShutdownAction::WaitDrain {
            remaining_ms: SDMA_DRAIN_TIMEOUT_MS - state.elapsed_ms,
            inflight: state.sdma_inflight,
        };
    }
    SdmaShutdownAction::ForceExitWithWarning {
        inflight: state.sdma_inflight,
        elapsed_ms: state.elapsed_ms,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TunerBridgeError {
    InvalidPath(&'static str),
    UnsupportedLever(String),
}

impl fmt::Display for TunerBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPath(field) => write!(f, "invalid path for {}", field),
            Self::UnsupportedLever(lever) => write!(f, "unsupported promotion lever: {}", lever),
        }
    }
}

impl std::error::Error for TunerBridgeError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TunerLaunchConfig {
    pub repo_root: PathBuf,
    pub minutes: u16,
    pub profile_path: Option<PathBuf>,
    pub state_db_path: Option<PathBuf>,
    pub stop_flag_dir: Option<PathBuf>,
    pub lever: Option<String>,
}

impl TunerLaunchConfig {
    pub fn default_15m(repo_root: impl Into<PathBuf>) -> Self {
        Self {
            repo_root: repo_root.into(),
            minutes: DEFAULT_TUNE_MINUTES,
            profile_path: None,
            state_db_path: None,
            stop_flag_dir: None,
            lever: None,
        }
    }
}

pub fn stop_flag_path(base_dir: &Path) -> PathBuf {
    base_dir.join(STOP_REQUESTED_FLAG)
}

pub fn is_stop_requested(base_dir: &Path) -> bool {
    stop_flag_path(base_dir).exists()
}

fn validate_path_text<'a>(path: &'a Path, field: &'static str) -> Result<&'a str, TunerBridgeError> {
    let text = path
        .to_str()
        .ok_or(TunerBridgeError::InvalidPath(field))?
        .trim();
    if text.is_empty() || text.starts_with('-') || text.chars().any(|c| c.is_control()) {
        return Err(TunerBridgeError::InvalidPath(field));
    }
    Ok(text)
}

pub fn build_tuner_command_args(config: &TunerLaunchConfig) -> Result<Vec<String>, TunerBridgeError> {
    let root_text = validate_path_text(&config.repo_root, "repo_root")?;
    let script_path = Path::new(root_text).join(TUNER_SCRIPT_REL_PATH);
    let script_text = validate_path_text(&script_path, "script_path")?.to_string();
    let clamped_minutes = config.minutes.clamp(MIN_TUNE_MINUTES, MAX_TUNE_MINUTES);
    let mut args = Vec::with_capacity(12);
    args.push(script_text);
    args.push("run".to_string());
    args.push("--minutes".to_string());
    args.push(clamped_minutes.to_string());

    if let Some(profile) = &config.profile_path {
        args.push("--profile".to_string());
        args.push(validate_path_text(profile, "profile_path")?.to_string());
    }
    if let Some(state_db) = &config.state_db_path {
        args.push("--state-db".to_string());
        args.push(validate_path_text(state_db, "state_db_path")?.to_string());
    }
    if let Some(stop_dir) = &config.stop_flag_dir {
        let dir_text = validate_path_text(stop_dir, "stop_flag_dir")?;
        let flag_path = stop_flag_path(Path::new(dir_text));
        args.push("--stop-flag".to_string());
        args.push(validate_path_text(&flag_path, "stop_flag")?.to_string());
    }
    if let Some(lever) = &config.lever {
        let trimmed = lever.trim();
        match trimmed {
            "runtime_flags" | "moe_pin" | "spec_stack" => {
                args.push("--lever".to_string());
                args.push(trimmed.to_string());
            }
            _ => return Err(TunerBridgeError::UnsupportedLever(lever.clone())),
        }
    }
    Ok(args)
}

/// Merge `$ROCM_PATH/lib` and `$ROCM_PATH/lib64` (defaulting to `/opt/rocm`) ahead of existing
/// `LD_LIBRARY_PATH` entries when those directories exist on disk.
pub fn merge_rocm_ld_library_path(rocm_path: Option<&str>, existing_ld: Option<&str>) -> Option<String> {
    let root_text = rocm_path
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.contains(':') && !s.chars().any(|c| c.is_control()))
        .unwrap_or("/opt/rocm");
    let root = Path::new(root_text);
    let mut entries: Vec<String> = Vec::with_capacity(8);
    for sub in ["lib", "lib64"] {
        let dir = root.join(sub);
        if dir.is_dir() {
            let text = dir.to_string_lossy().trim_end_matches('/').to_string();
            if !text.is_empty() && !entries.iter().any(|e| e == &text) {
                entries.push(text);
            }
        }
    }
    if entries.is_empty() {
        return None;
    }
    if let Some(existing) = existing_ld {
        for raw_part in existing.split(':') {
            let part = raw_part.trim().trim_end_matches('/');
            if !part.is_empty() && !part.chars().any(|c| c.is_control()) && !entries.iter().any(|e| e == part) {
                entries.push(part.to_string());
            }
        }
    }
    Some(entries.join(":"))
}

/// Build a ready-to-spawn `Command` for the auto-tuner with validated arguments,
/// Linux ROCm `LD_LIBRARY_PATH` preservation, and dedicated process-group isolation.
pub fn build_tuner_command(
    python_bin: &Path,
    config: &TunerLaunchConfig,
) -> Result<std::process::Command, TunerBridgeError> {
    let py_text = validate_path_text(python_bin, "python_bin")?;
    let root_text = validate_path_text(&config.repo_root, "repo_root")?;
    let args = build_tuner_command_args(config)?;
    let mut cmd = std::process::Command::new(py_text);
    cmd.args(args)
        .current_dir(root_text)
        .stdin(std::process::Stdio::null());
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        // Enforce native gfx1101 execution on ROCm 10.2 by scrubbing any inherited override.
        cmd.env_remove("HSA_OVERRIDE_GFX_VERSION");
        let rocm_path = std::env::var("ROCM_PATH").ok();
        let existing_ld = std::env::var("LD_LIBRARY_PATH").ok();
        if let Some(ld) = merge_rocm_ld_library_path(rocm_path.as_deref(), existing_ld.as_deref()) {
            cmd.env("LD_LIBRARY_PATH", ld);
        }
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    Ok(cmd)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdma_shutdown_state_machine_transitions() {
        assert_eq!(
            evaluate_sdma_shutdown(SdmaShutdownState {
                sdma_inflight: 2,
                elapsed_ms: 0,
                shutdown_requested: false,
            }),
            SdmaShutdownAction::RequestShutdown {
                endpoint: SHUTDOWN_ENDPOINT
            }
        );
        assert_eq!(
            evaluate_sdma_shutdown(SdmaShutdownState {
                sdma_inflight: 1,
                elapsed_ms: 1_200,
                shutdown_requested: true,
            }),
            SdmaShutdownAction::WaitDrain {
                remaining_ms: 3_300,
                inflight: 1
            }
        );
        assert_eq!(
            evaluate_sdma_shutdown(SdmaShutdownState {
                sdma_inflight: 0,
                elapsed_ms: 1_500,
                shutdown_requested: true,
            }),
            SdmaShutdownAction::SafeToExit
        );
        assert_eq!(
            evaluate_sdma_shutdown(SdmaShutdownState {
                sdma_inflight: 1,
                elapsed_ms: SDMA_DRAIN_TIMEOUT_MS,
                shutdown_requested: true,
            }),
            SdmaShutdownAction::ForceExitWithWarning {
                inflight: 1,
                elapsed_ms: SDMA_DRAIN_TIMEOUT_MS
            }
        );
    }

    #[test]
    fn builds_default_15m_args_and_rejects_bad_lever() {
        let cfg = TunerLaunchConfig::default_15m("K:\\Strata");
        let args = build_tuner_command_args(&cfg).unwrap();
        assert_eq!(args[1], "run");
        assert_eq!(args[2], "--minutes");
        assert_eq!(args[3], "15");

        let mut bad = cfg;
        bad.lever = Some("invalid_lever".to_string());
        let err = build_tuner_command_args(&bad).unwrap_err();
        assert!(matches!(err, TunerBridgeError::UnsupportedLever(_)));
        assert!(err.to_string().contains("invalid_lever"));
    }

    #[test]
    fn clamps_minutes_and_builds_optional_flags() {
        let mut cfg = TunerLaunchConfig::default_15m("K:\\Strata");
        cfg.minutes = 1;
        cfg.profile_path = Some(PathBuf::from("K:\\Strata\\ACTIVE.json"));
        cfg.state_db_path = Some(PathBuf::from("K:\\Strata\\tune.db"));
        cfg.stop_flag_dir = Some(PathBuf::from("K:\\Strata\\run"));
        cfg.lever = Some("  spec_stack  ".to_string());

        let args = build_tuner_command_args(&cfg).unwrap();
        assert_eq!(args[3], MIN_TUNE_MINUTES.to_string());
        assert!(args.windows(2).any(|w| w == ["--profile", "K:\\Strata\\ACTIVE.json"]));
        assert!(args.windows(2).any(|w| w == ["--state-db", "K:\\Strata\\tune.db"]));
        assert!(args.windows(2).any(|w| w[0] == "--stop-flag" && w[1].ends_with(STOP_REQUESTED_FLAG)));
        assert!(args.windows(2).any(|w| w == ["--lever", "spec_stack"]));

        cfg.minutes = 999;
        cfg.lever = Some("moe_pin".to_string());
        let upper = build_tuner_command_args(&cfg).unwrap();
        assert_eq!(upper[3], MAX_TUNE_MINUTES.to_string());
    }

    #[test]
    fn rejects_empty_control_and_flag_like_paths() {
        for bad_path in ["", "   ", "K:\\Strata\nbad", "K:\\Strata\0bad", "--injected-flag"] {
            let cfg = TunerLaunchConfig::default_15m(bad_path);
            let err = build_tuner_command_args(&cfg).unwrap_err();
            assert_eq!(err, TunerBridgeError::InvalidPath("repo_root"));
            assert_eq!(err.to_string(), "invalid path for repo_root");
        }
    }

    #[test]
    fn stop_flag_path_and_existence_check() {
        let temp_dir = std::env::temp_dir().join("strata_rx7800xt_nonexistent_dir_test");
        let flag = stop_flag_path(&temp_dir);
        assert!(flag.ends_with(STOP_REQUESTED_FLAG));
        assert!(!is_stop_requested(&temp_dir));
    }

    #[test]
    fn builds_tuner_command_and_merges_rocm_library_paths() {
        let root = std::env::temp_dir().join(format!("strata-tuner-rocm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let rocm_lib = root.join("rocm/lib");
        let rocm_lib64 = root.join("rocm/lib64");
        std::fs::create_dir_all(&rocm_lib).unwrap();
        std::fs::create_dir_all(&rocm_lib64).unwrap();

        let rocm_root = root.join("rocm");
        let merged = merge_rocm_ld_library_path(
            rocm_root.to_str(),
            Some("/usr/local/lib:/opt/custom/lib"),
        )
        .expect("merged LD_LIBRARY_PATH");
        assert!(merged.starts_with(&rocm_lib.to_string_lossy().into_owned()));
        assert!(merged.contains(&rocm_lib64.to_string_lossy().into_owned()));
        assert!(merged.ends_with("/usr/local/lib:/opt/custom/lib"));

        let cfg = TunerLaunchConfig::default_15m(&root);
        assert!(build_tuner_command(Path::new("/usr/bin/python3"), &cfg).is_ok());
        assert_eq!(
            build_tuner_command(Path::new("--bad-python"), &cfg).unwrap_err(),
            TunerBridgeError::InvalidPath("python_bin")
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
