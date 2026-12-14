#![cfg(feature = "rx7800xt-custom")]

//! Zone-A isolated RX 7800 XT (gfx1101 / Windows 11) Tauri shell module.
//! Compiled only when Cargo feature `rx7800xt-custom` is enabled (`std` only).

pub mod adlx_dxgi;
pub mod boot_check;
pub mod health_tray;
pub mod tuner_bridge;

pub use adlx_dxgi::{
    accumulate_session_jpy, classify_ladder_level, classify_ladder_level_with_junction,
    pick_amd_gpu_temp_c, TelemetryCollector, DEFAULT_JPY_PER_KWH, TJUNCTION_THROTTLE_C,
    TJUNCTION_WARN_C, WDDM_VRAM_CAP_MIB,
};
pub use boot_check::{
    verify_current_env, verify_env_with, verify_p0_extended_env_with, verify_v0229_env_with,
    BootCheckItem, BootCheckReport, CheckSeverity,
};
pub use health_tray::{
    format_tray_tooltip, format_tray_tooltip_telemetry, HealthLevel, HealthSnapshot,
    TelemetryProvider, TelemetrySnapshot, TelemetrySource,
};
pub use tuner_bridge::{
    build_tuner_command_args, evaluate_sdma_shutdown, is_stop_requested, stop_flag_path,
    SdmaShutdownAction, SdmaShutdownState, TunerBridgeError, TunerLaunchConfig,
    DEFAULT_TUNE_MINUTES, SDMA_DRAIN_TIMEOUT_MS, SHUTDOWN_ENDPOINT, STOP_REQUESTED_FLAG,
    TUNER_SCRIPT_REL_PATH,
};

pub const FEATURE_NAME: &str = "rx7800xt-custom";
pub const UPDATER_LOCKED_OUT: bool = true;

#[inline]
pub const fn is_updater_locked_out() -> bool {
    UPDATER_LOCKED_OUT
}

#[derive(Debug, Clone, PartialEq)]
pub struct StartupDiagnostics {
    pub boot_report: BootCheckReport,
    pub initial_health: HealthLevel,
    pub tray_tooltip: String,
    pub updater_locked_out: bool,
}

pub fn build_startup_diagnostics(snapshot: &HealthSnapshot) -> StartupDiagnostics {
    StartupDiagnostics {
        boot_report: verify_current_env(),
        initial_health: HealthLevel::from_snapshot(snapshot),
        tray_tooltip: format_tray_tooltip(snapshot),
        updater_locked_out: is_updater_locked_out(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn updater_locked_out() {
        assert!(UPDATER_LOCKED_OUT);
        assert!(is_updater_locked_out());
        assert_eq!(FEATURE_NAME, "rx7800xt-custom");
    }

    #[test]
    fn startup_diagnostics_combines_health_and_lockout() {
        let snapshot = HealthSnapshot::healthy_default();
        let diag = build_startup_diagnostics(&snapshot);
        assert!(diag.updater_locked_out);
        assert_eq!(diag.initial_health, HealthLevel::Green);
        assert!(diag.tray_tooltip.contains("正常"));
        assert!(diag.boot_report.items.len() >= 11);
    }

    #[test]
    fn startup_diagnostics_reflects_red_thermal_or_ssd_violation() {
        let mut snapshot = HealthSnapshot::healthy_default();
        snapshot.zero_ssd_ok = false;
        snapshot.reboot_required = true;
        let diag = build_startup_diagnostics(&snapshot);
        assert_eq!(diag.initial_health, HealthLevel::Red);
        assert!(diag.tray_tooltip.contains("要対応"));
        assert!(diag.tray_tooltip.contains("0-SSD 超過"));
        assert!(diag.tray_tooltip.contains("再起動推奨"));
    }
}
