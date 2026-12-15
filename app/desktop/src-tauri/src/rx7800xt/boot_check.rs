#![cfg(feature = "rx7800xt-custom")]

//! Fast boot-time invariant verification for RX 7800 XT (gfx1101).
//! Platform-aware: enforces Linux ROCm 10.2 invariants on Linux without Windows 11 WDDM rules,
//! and preserves v0.2.29 / PR #8737 Win11 HIP guardrails on non-Linux platforms.

use std::env;

pub const ENV_GPU_MAX_HW_QUEUES: &str = "GPU_MAX_HW_QUEUES";
pub const ENV_HSA_OVERRIDE_GFX_VERSION: &str = "HSA_OVERRIDE_GFX_VERSION";
pub const ENV_STRATA_HC_Q8: &str = "STRATA_HC_Q8";
pub const ENV_STRATA_HIP_GRAPH: &str = "STRATA_HIP_GRAPH";
pub const ENV_STRATA_HIP_VMM: &str = "STRATA_HIP_VMM";
pub const ENV_STRATA_VERIFY_ASYNC_LAUNCH: &str = "STRATA_VERIFY_ASYNC_LAUNCH";
pub const ENV_PAL_DISABLE_SDMA: &str = "PAL_DISABLE_SDMA";
pub const ENV_STRATA_DRIVE_TEMP: &str = "STRATA_DRIVE_TEMP";

// PR #8737 blocked MTP flags on gfx1101 HIP
pub const ENV_STRATA_MTP_COND_GRAPH: &str = "STRATA_MTP_COND_GRAPH";
pub const ENV_STRATA_MTP_DUAL_STREAM: &str = "STRATA_MTP_DUAL_STREAM";
pub const ENV_STRATA_MTP_FAST_PROB_SAMPLE: &str = "STRATA_MTP_FAST_PROB_SAMPLE";

// PR #8737 conditional MTP exactness & compatibility flags
pub const ENV_STRATA_MTP_STOCH_TAU: &str = "STRATA_MTP_STOCH_TAU";
pub const ENV_STRATA_MTP_CONF_TAU: &str = "STRATA_MTP_CONF_TAU";
pub const ENV_STRATA_SPEC_PROB: &str = "STRATA_SPEC_PROB";
pub const ENV_STRATA_SPEC_PROB_GATE: &str = "STRATA_SPEC_PROB_GATE";
pub const ENV_STRATA_MTP_2TIER_VOCAB: &str = "STRATA_MTP_2TIER_VOCAB";
pub const ENV_STRATA_MTP_Q8_SM60: &str = "STRATA_MTP_Q8_SM60";
pub const ENV_ROCM_PATH: &str = "ROCM_PATH";
pub const ENV_LD_LIBRARY_PATH: &str = "LD_LIBRARY_PATH";

pub const BLOCKED_MTP_FLAGS: [(&str, &str); 3] = [
    (
        ENV_STRATA_MTP_COND_GRAPH,
        "HIP は hipGraphConditionalHandle 非対応のため無効化してください（PR #8737）",
    ),
    (
        ENV_STRATA_MTP_DUAL_STREAM,
        "CUDA 専用のため gfx1101 HIP では無効化してください（PR #8737）",
    ),
    (
        ENV_STRATA_MTP_FAST_PROB_SAMPLE,
        "CUDA 専用（#if !defined(__HIPCC__)）のため Wave32 HIP 移植まで無効化してください（PR #8737）",
    ),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckSeverity {
    Pass,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BootCheckItem {
    pub key: &'static str,
    pub severity: CheckSeverity,
    pub actual: Option<String>,
    pub expected: &'static str,
    pub message_ja: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BootCheckReport {
    pub ok: bool,
    pub items: Vec<BootCheckItem>,
}

impl BootCheckReport {
    pub fn errors(&self) -> Vec<&BootCheckItem> {
        self.items
            .iter()
            .filter(|i| i.severity == CheckSeverity::Error)
            .collect()
    }

    pub fn summary_ja(&self) -> String {
        if self.ok {
            return format!("RX 7800 XT 起動前チェック: 全{}項目正常", self.items.len());
        }
        let failed: Vec<&str> = self
            .items
            .iter()
            .filter(|i| i.severity == CheckSeverity::Error)
            .map(|i| i.key)
            .collect();
        format!(
            "RX 7800 XT 起動前チェック: {}件の環境設定違反 ({})",
            failed.len(),
            failed.join(", ")
        )
    }
}

pub fn verify_current_env() -> BootCheckReport {
    verify_v0229_env_with(|key| env::var(key).ok())
}

pub fn verify_env_with<F>(lookup: F) -> BootCheckReport
where
    F: Fn(&str) -> Option<String>,
{
    verify_v0229_env_with(lookup)
}

/// Round 24+ P0 boot invariant check (delegates to platform-aware v0.2.29 invariant suite).
pub fn verify_p0_extended_env_with<F>(lookup: F) -> BootCheckReport
where
    F: Fn(&str) -> Option<String>,
{
    verify_v0229_env_with(lookup)
}

/// Platform-aware Strata v0.2.29 / PR #8737 / #7682 / #8676 hard invariant verification.
/// On Linux (ROCm 10.2), delegates to `verify_linux_rocm102_env_with` so stale Windows 11 WDDM
/// restrictions never fail boot-check.
pub fn verify_v0229_env_with<F>(lookup: F) -> BootCheckReport
where
    F: Fn(&str) -> Option<String>,
{
    #[cfg(target_os = "linux")]
    {
        verify_linux_rocm102_env_with(lookup)
    }
    #[cfg(not(target_os = "linux"))]
    {
        verify_windows_v0229_env_with(lookup)
    }
}

/// Windows 11 WDDM / Strata v0.2.29 hard invariant verification (testable on any host OS).
pub fn verify_windows_v0229_env_with<F>(lookup: F) -> BootCheckReport
where
    F: Fn(&str) -> Option<String>,
{
    let items = vec![
        check_hw_queues(lookup(ENV_GPU_MAX_HW_QUEUES)),
        check_unset_with_reason(
            ENV_HSA_OVERRIDE_GFX_VERSION,
            lookup(ENV_HSA_OVERRIDE_GFX_VERSION),
            "gfx1101 ネイティブ実行のため未設定にしてください。",
        ),
        check_exact_value(
            ENV_STRATA_HC_Q8,
            "0",
            lookup(ENV_STRATA_HC_Q8),
            "gfx1101 (#8345) では STRATA_HC_Q8=0 を明示設定してください。",
        ),
        check_exact_value(
            ENV_STRATA_HIP_GRAPH,
            "0",
            lookup(ENV_STRATA_HIP_GRAPH),
            "Windows 11 HIP では STRATA_HIP_GRAPH=0 を明示設定してください。",
        ),
        check_exact_value(
            ENV_STRATA_HIP_VMM,
            "0",
            lookup(ENV_STRATA_HIP_VMM),
            "Windows 11 WDDM では #8720 対策として STRATA_HIP_VMM=0 を設定してください。",
        ),
        check_exact_value(
            ENV_STRATA_VERIFY_ASYNC_LAUNCH,
            "0",
            lookup(ENV_STRATA_VERIFY_ASYNC_LAUNCH),
            "ROCm 10.2 (rocm-systems#17667) では STRATA_VERIFY_ASYNC_LAUNCH=0 を設定してください。",
        ),
        check_exact_value(
            ENV_PAL_DISABLE_SDMA,
            "1",
            lookup(ENV_PAL_DISABLE_SDMA),
            "CP-DMA 16 GB/s 経路維持 (#12571) のため PAL_DISABLE_SDMA=1 を設定してください。",
        ),
        check_unset_with_reason(
            ENV_STRATA_DRIVE_TEMP,
            lookup(ENV_STRATA_DRIVE_TEMP),
            "#7682 Win11 BSOD / NVMe 0-SSD 起動防止のため未設定にしてください。",
        ),
    ];

    finalize_report(items, &lookup)
}

/// Ubuntu 24.04.5 LTS / ROCm 10.2 / RX 7800 XT (gfx1101) boot invariant verification.
/// Allows Linux ROCm 10.2 optimizations (e.g. `STRATA_HIP_GRAPH=1`, `STRATA_VERIFY_ASYNC_LAUNCH=1`)
/// and never fails due to Windows 11 WDDM-only rules.
pub fn verify_current_linux_rocm102_env() -> BootCheckReport {
    verify_linux_rocm102_env_with(|key| env::var(key).ok())
}

pub fn verify_linux_rocm102_env_with<F>(lookup: F) -> BootCheckReport
where
    F: Fn(&str) -> Option<String>,
{
    let items = vec![
        check_hw_queues(lookup(ENV_GPU_MAX_HW_QUEUES)),
        check_unset_with_reason(
            ENV_HSA_OVERRIDE_GFX_VERSION,
            lookup(ENV_HSA_OVERRIDE_GFX_VERSION),
            "ROCm 10.2 gfx1101 ネイティブ実行のため未設定にしてください。",
        ),
        check_unset_or_off(
            ENV_STRATA_HC_Q8,
            lookup(ENV_STRATA_HC_Q8),
            "gfx1101 (#8345) では STRATA_HC_Q8 は 0 または未設定にしてください。",
        ),
        check_linux_optional_toggle(
            ENV_STRATA_HIP_GRAPH,
            lookup(ENV_STRATA_HIP_GRAPH),
            "1",
            "Linux ROCm 10.2 では STRATA_HIP_GRAPH=1 を推奨します（0 または未設定も許可）。",
        ),
        check_unset_or_off(
            ENV_STRATA_HIP_VMM,
            lookup(ENV_STRATA_HIP_VMM),
            "Linux ROCm 10.2 では STRATA_HIP_VMM は 0 または未設定にしてください。",
        ),
        check_linux_optional_toggle(
            ENV_STRATA_VERIFY_ASYNC_LAUNCH,
            lookup(ENV_STRATA_VERIFY_ASYNC_LAUNCH),
            "1",
            "Linux ROCm 10.2 では STRATA_VERIFY_ASYNC_LAUNCH は 1 / 0 / 未設定のいずれも許可されます。",
        ),
        check_linux_ignored_wddm_flag(ENV_PAL_DISABLE_SDMA, lookup(ENV_PAL_DISABLE_SDMA)),
        check_unset_with_reason(
            ENV_STRATA_DRIVE_TEMP,
            lookup(ENV_STRATA_DRIVE_TEMP),
            "0-SSD 維持のため未設定にしてください。",
        ),
        check_rocm_ld_library_path(lookup(ENV_ROCM_PATH), lookup(ENV_LD_LIBRARY_PATH)),
    ];

    finalize_report(items, &lookup)
}

fn finalize_report<F>(mut items: Vec<BootCheckItem>, lookup: &F) -> BootCheckReport
where
    F: Fn(&str) -> Option<String>,
{
    append_mtp_checks(&mut items, lookup);
    let ok = items.iter().all(|item| item.severity == CheckSeverity::Pass);
    BootCheckReport { ok, items }
}

fn check_linux_optional_toggle(
    key: &'static str,
    actual: Option<String>,
    recommended: &'static str,
    guidance_ja: &'static str,
) -> BootCheckItem {
    let trimmed = actual.as_deref().map(str::trim).unwrap_or("");
    if trimmed.is_empty()
        || trimmed == "0"
        || trimmed == "1"
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("on")
        || trimmed.eq_ignore_ascii_case("off")
    {
        let status_ja = if trimmed.is_empty() {
            format!("{key} は未設定です（許可、推奨: {recommended}）。{guidance_ja}")
        } else if trimmed == recommended {
            format!("{key}={trimmed} を確認しました（推奨・正常）。")
        } else {
            format!("{key}={trimmed} を確認しました（許可、推奨: {recommended}）。")
        };
        BootCheckItem {
            key,
            severity: CheckSeverity::Pass,
            actual,
            expected: "1 (recommended), 0, or <unset>",
            message_ja: status_ja,
        }
    } else {
        BootCheckItem {
            key,
            severity: CheckSeverity::Error,
            actual: Some(trimmed.to_string()),
            expected: "1 (recommended), 0, or <unset>",
            message_ja: format!("{key}={trimmed} は不正値です。{guidance_ja}"),
        }
    }
}

fn check_linux_ignored_wddm_flag(key: &'static str, actual: Option<String>) -> BootCheckItem {
    BootCheckItem {
        key,
        severity: CheckSeverity::Pass,
        actual,
        expected: "<not required on Linux>",
        message_ja: format!("{key} は Windows 11 WDDM 専用のため Linux ROCm 10.2 では必須ではありません（正常）。"),
    }
}

fn check_rocm_ld_library_path(rocm_path: Option<String>, ld_library_path: Option<String>) -> BootCheckItem {
    let explicit_rocm = rocm_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    // When ROCM_PATH is not explicitly overridden, system ldconfig (/etc/ld.so.conf.d/rocm.conf)
    // can resolve /opt/rocm/lib without requiring LD_LIBRARY_PATH to be set.
    let Some(raw_root) = explicit_rocm else {
        return BootCheckItem {
            key: ENV_LD_LIBRARY_PATH,
            severity: CheckSeverity::Pass,
            actual: ld_library_path,
            expected: "$ROCM_PATH/lib, $ROCM_PATH/lib64, or system ldconfig",
            message_ja: "ROCM_PATH 未指定のためシステム ROCm ライブラリ経路（ldconfig / /opt/rocm/lib）を使用します（正常）。".to_string(),
        };
    };

    let root = raw_root.trim_end_matches('/');
    let root = if root.is_empty() { "/opt/rocm" } else { root };
    let want_lib = format!("{root}/lib");
    let want_lib64 = format!("{root}/lib64");
    let has_rocm_lib = ld_library_path
        .as_deref()
        .map(|ld| {
            ld.split(':')
                .map(|e| e.trim().trim_end_matches('/'))
                .any(|e| e == want_lib || e == want_lib64)
        })
        .unwrap_or(false);
    if has_rocm_lib {
        BootCheckItem {
            key: ENV_LD_LIBRARY_PATH,
            severity: CheckSeverity::Pass,
            actual: ld_library_path,
            expected: "$ROCM_PATH/lib or $ROCM_PATH/lib64",
            message_ja: format!("LD_LIBRARY_PATH に ROCm 10.2 ライブラリ経路 ({want_lib} / {want_lib64}) を確認しました（正常）。"),
        }
    } else {
        BootCheckItem {
            key: ENV_LD_LIBRARY_PATH,
            severity: CheckSeverity::Error,
            actual: ld_library_path,
            expected: "$ROCM_PATH/lib or $ROCM_PATH/lib64",
            message_ja: format!("LD_LIBRARY_PATH に {want_lib} または {want_lib64} を含めてください（ROCm 10.2 共有ライブラリ解決）。"),
        }
    }
}

fn append_mtp_checks<F>(items: &mut Vec<BootCheckItem>, lookup: &F)
where
    F: Fn(&str) -> Option<String>,
{
    for &(mtp_key, mtp_reason) in &BLOCKED_MTP_FLAGS {
        items.push(check_unset_or_off(mtp_key, lookup(mtp_key), mtp_reason));
    }

    for tau_key in [ENV_STRATA_MTP_STOCH_TAU, ENV_STRATA_MTP_CONF_TAU] {
        if let Some(raw) = lookup(tau_key) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                match trimmed.parse::<f64>() {
                    Ok(val) if val.is_finite() && (0.0..=1.0).contains(&val) => {
                        let spec_prob = lookup(ENV_STRATA_SPEC_PROB);
                        if val > 0.0 && spec_prob.as_deref().map(str::trim) == Some("1") {
                            let gate = lookup(ENV_STRATA_SPEC_PROB_GATE);
                            if gate.as_deref().map_or(false, |s| s.trim().eq_ignore_ascii_case("top")) {
                                items.push(BootCheckItem {
                                    key: tau_key,
                                    severity: CheckSeverity::Pass,
                                    actual: Some(trimmed.to_string()),
                                    expected: "top",
                                    message_ja: format!(
                                        "{}={} と STRATA_SPEC_PROB_GATE=top を確認しました（正常）。",
                                        tau_key, trimmed
                                    ),
                                });
                            } else {
                                items.push(BootCheckItem {
                                    key: tau_key,
                                    severity: CheckSeverity::Error,
                                    actual: gate,
                                    expected: "top",
                                    message_ja: format!(
                                        "{}={} かつ STRATA_SPEC_PROB=1 の場合は ΔKLD=0.0 維持のため STRATA_SPEC_PROB_GATE=top が必須です（PR #8737）。",
                                        tau_key, trimmed
                                    ),
                                });
                            }
                        }
                    }
                    _ => {
                        items.push(BootCheckItem {
                            key: tau_key,
                            severity: CheckSeverity::Error,
                            actual: Some(trimmed.to_string()),
                            expected: "[0.0, 1.0]",
                            message_ja: format!(
                                "{}={} は [0.0, 1.0] の有限小数である必要があります（PR #8737）。",
                                tau_key, trimmed
                            ),
                        });
                    }
                }
            }
        }
    }

    if lookup(ENV_STRATA_MTP_2TIER_VOCAB).as_deref().map(str::trim) == Some("1")
        && lookup(ENV_STRATA_MTP_Q8_SM60).as_deref().map(str::trim) == Some("1")
    {
        items.push(BootCheckItem {
            key: ENV_STRATA_MTP_2TIER_VOCAB,
            severity: CheckSeverity::Error,
            actual: Some("1 (with STRATA_MTP_Q8_SM60=1)".to_string()),
            expected: "STRATA_MTP_Q8_SM60 unset/0",
            message_ja: "STRATA_MTP_2TIER_VOCAB=1 は STRATA_MTP_Q8_SM60=1 と併用できません（PR #8737 mtp.cpp:1168）。".to_string(),
        });
    }
}

fn check_hw_queues(actual: Option<String>) -> BootCheckItem {
    let trimmed = actual.as_deref().map(str::trim).unwrap_or("");
    if trimmed.is_empty() {
        BootCheckItem {
            key: ENV_GPU_MAX_HW_QUEUES,
            severity: CheckSeverity::Pass,
            actual,
            expected: "<unset>",
            message_ja: format!("{} は未設定です（正常）。", ENV_GPU_MAX_HW_QUEUES),
        }
    } else {
        let detail = match trimmed {
            "1" => "16K prefill が -38% 劣化します",
            "6" => "TheRock #9306 デッドロックを誘発します",
            _ => "gfx1101 では未設定を維持してください",
        };
        BootCheckItem {
            key: ENV_GPU_MAX_HW_QUEUES,
            severity: CheckSeverity::Error,
            actual: Some(trimmed.to_string()),
            expected: "<unset>",
            message_ja: format!(
                "{}={} が設定されています（{}）。未設定にしてください。",
                ENV_GPU_MAX_HW_QUEUES, trimmed, detail
            ),
        }
    }
}

fn check_unset_with_reason(
    key: &'static str,
    actual: Option<String>,
    reason_ja: &'static str,
) -> BootCheckItem {
    let trimmed = actual.as_deref().map(str::trim).unwrap_or("");
    if trimmed.is_empty() {
        BootCheckItem {
            key,
            severity: CheckSeverity::Pass,
            actual,
            expected: "<unset>",
            message_ja: format!("{} は未設定です（正常）。", key),
        }
    } else {
        BootCheckItem {
            key,
            severity: CheckSeverity::Error,
            actual: Some(trimmed.to_string()),
            expected: "<unset>",
            message_ja: format!("{}={} が設定されています。{}", key, trimmed, reason_ja),
        }
    }
}

fn check_unset_or_off(
    key: &'static str,
    actual: Option<String>,
    reason_ja: &'static str,
) -> BootCheckItem {
    let trimmed = actual.as_deref().map(str::trim).unwrap_or("");
    if trimmed.is_empty()
        || trimmed == "0"
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("off")
    {
        BootCheckItem {
            key,
            severity: CheckSeverity::Pass,
            actual,
            expected: "<unset or 0>",
            message_ja: format!("{} は未設定/無効です（正常）。", key),
        }
    } else {
        BootCheckItem {
            key,
            severity: CheckSeverity::Error,
            actual: Some(trimmed.to_string()),
            expected: "<unset or 0>",
            message_ja: format!("{}={} はブロック対象です。{}", key, trimmed, reason_ja),
        }
    }
}

fn check_exact_value(
    key: &'static str,
    expected: &'static str,
    actual: Option<String>,
    remediation_ja: &'static str,
) -> BootCheckItem {
    let trimmed = actual.as_deref().map(str::trim);
    if trimmed == Some(expected) {
        BootCheckItem {
            key,
            severity: CheckSeverity::Pass,
            actual: Some(expected.to_string()),
            expected,
            message_ja: format!("{}={} を確認しました（正常）。", key, expected),
        }
    } else {
        let message_ja = match trimmed {
            Some(v) if !v.is_empty() => format!("{}={}。{}", key, v, remediation_ja),
            _ => format!("{} が未設定です。{}", key, remediation_ja),
        };
        BootCheckItem {
            key,
            severity: CheckSeverity::Error,
            actual,
            expected,
            message_ja,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn nominal_v0229_env() -> BTreeMap<&'static str, &'static str> {
        let mut env = BTreeMap::new();
        env.insert(ENV_STRATA_HC_Q8, "0");
        env.insert(ENV_STRATA_HIP_GRAPH, "0");
        env.insert(ENV_STRATA_HIP_VMM, "0");
        env.insert(ENV_STRATA_VERIFY_ASYNC_LAUNCH, "0");
        env.insert(ENV_PAL_DISABLE_SDMA, "1");
        env
    }

    fn run_map(map: &BTreeMap<&'static str, &'static str>) -> BootCheckReport {
        verify_v0229_env_with(|k| map.get(k).map(|v| (*v).to_string()))
    }

    fn run_windows_map(map: &BTreeMap<&'static str, &'static str>) -> BootCheckReport {
        verify_windows_v0229_env_with(|k| map.get(k).map(|v| (*v).to_string()))
    }

    fn run_linux_map(map: &BTreeMap<&'static str, &'static str>) -> BootCheckReport {
        verify_linux_rocm102_env_with(|k| map.get(k).map(|v| (*v).to_string()))
    }

    #[test]
    fn verifies_all_v0229_invariants_pass() {
        let ok_env = nominal_v0229_env();
        let rep = run_map(&ok_env);
        assert!(rep.ok, "expected pass, got errors: {:?}", rep.errors());
        assert!(rep.items.len() >= 11);
        assert!(rep.summary_ja().contains(&format!("全{}項目正常", rep.items.len())));
        assert!(verify_env_with(|k| ok_env.get(k).map(|v| (*v).to_string())).ok);
        assert!(verify_p0_extended_env_with(|k| ok_env.get(k).map(|v| (*v).to_string())).ok);

        let win_rep = run_windows_map(&ok_env);
        assert!(win_rep.ok, "expected windows pass, got errors: {:?}", win_rep.errors());
        assert_eq!(win_rep.items.len(), 11);
        assert!(win_rep.summary_ja().contains("全11項目正常"));
    }

    #[test]
    fn rejects_unset_required_flags_on_windows() {
        for required_key in [
            ENV_STRATA_HC_Q8,
            ENV_STRATA_HIP_GRAPH,
            ENV_STRATA_HIP_VMM,
            ENV_STRATA_VERIFY_ASYNC_LAUNCH,
            ENV_PAL_DISABLE_SDMA,
        ] {
            let mut env = nominal_v0229_env();
            env.remove(required_key);
            let rep = run_windows_map(&env);
            assert!(!rep.ok, "missing {} must fail on Windows", required_key);
            assert_eq!(rep.errors()[0].key, required_key);
        }
    }

    #[test]
    fn linux_rocm102_allows_hip_graph_and_unset_wddm_flags() {
        // Empty environment must pass on Linux ROCm 10.2 (no WDDM-only flags required).
        let empty: BTreeMap<&'static str, &'static str> = BTreeMap::new();
        let rep_empty = run_linux_map(&empty);
        assert!(rep_empty.ok, "empty Linux env should pass, got: {:?}", rep_empty.errors());
        assert!(rep_empty.items.len() >= 11);

        // STRATA_HIP_GRAPH=1, 0, or unset all pass; STRATA_VERIFY_ASYNC_LAUNCH=1, 0, or unset all pass.
        for hip_graph in [Some("1"), Some("0"), None] {
            for async_launch in [Some("1"), Some("0"), None] {
                let mut env = BTreeMap::new();
                if let Some(v) = hip_graph {
                    env.insert(ENV_STRATA_HIP_GRAPH, v);
                }
                if let Some(v) = async_launch {
                    env.insert(ENV_STRATA_VERIFY_ASYNC_LAUNCH, v);
                }
                env.insert(ENV_STRATA_HIP_VMM, "0");
                env.insert(ENV_STRATA_HC_Q8, "0");
                let rep = run_linux_map(&env);
                assert!(
                    rep.ok,
                    "Linux ROCm 10.2 should allow HIP_GRAPH={:?}, ASYNC_LAUNCH={:?}, got: {:?}",
                    hip_graph,
                    async_launch,
                    rep.errors()
                );
            }
        }

        // STRATA_HC_Q8=1 and STRATA_HIP_VMM=1 must still be rejected on Linux.
        for bad_key in [ENV_STRATA_HC_Q8, ENV_STRATA_HIP_VMM] {
            let mut bad_env = BTreeMap::new();
            bad_env.insert(bad_key, "1");
            let rep = run_linux_map(&bad_env);
            assert!(!rep.ok, "{}=1 must fail on Linux", bad_key);
            assert_eq!(rep.errors()[0].key, bad_key);
        }
    }

    #[test]
    fn rejects_forbidden_unset_invariants() {
        for (forbidden_key, bad_val) in [
            (ENV_GPU_MAX_HW_QUEUES, "1"),
            (ENV_GPU_MAX_HW_QUEUES, "6"),
            (ENV_HSA_OVERRIDE_GFX_VERSION, "11.0.1"),
            (ENV_STRATA_DRIVE_TEMP, "1"),
        ] {
            let mut env = nominal_v0229_env();
            env.insert(forbidden_key, bad_val);
            let rep = run_map(&env);
            assert!(!rep.ok, "{}={} must fail", forbidden_key, bad_val);
            assert_eq!(rep.errors()[0].key, forbidden_key);
            if forbidden_key == ENV_GPU_MAX_HW_QUEUES && bad_val == "6" {
                assert!(rep.errors()[0].message_ja.contains("9306"));
            }
        }
    }

    #[test]
    fn enforces_pr8737_blocked_mtp_flags() {
        for blocked_key in [
            ENV_STRATA_MTP_COND_GRAPH,
            ENV_STRATA_MTP_DUAL_STREAM,
            ENV_STRATA_MTP_FAST_PROB_SAMPLE,
        ] {
            let mut ok_off = nominal_v0229_env();
            ok_off.insert(blocked_key, "0");
            assert!(run_map(&ok_off).ok, "{}=0 should pass", blocked_key);

            let mut ok_false = nominal_v0229_env();
            ok_false.insert(blocked_key, "FALSE");
            assert!(run_map(&ok_false).ok, "{}=FALSE should pass", blocked_key);

            let mut bad = nominal_v0229_env();
            bad.insert(blocked_key, "1");
            let rep = run_map(&bad);
            assert!(!rep.ok, "{}=1 must fail", blocked_key);
            assert_eq!(rep.errors()[0].key, blocked_key);
        }
    }

    #[test]
    fn enforces_pr8737_tau_bounds_and_top_gate() {
        let mut bad_tau = nominal_v0229_env();
        bad_tau.insert(ENV_STRATA_MTP_STOCH_TAU, "1.5");
        assert!(!run_map(&bad_tau).ok);

        let mut bad_nan = nominal_v0229_env();
        bad_nan.insert(ENV_STRATA_MTP_CONF_TAU, "NaN");
        assert!(!run_map(&bad_nan).ok);

        let mut missing_gate = nominal_v0229_env();
        missing_gate.insert(ENV_STRATA_MTP_STOCH_TAU, "0.25");
        missing_gate.insert(ENV_STRATA_SPEC_PROB, "1");
        let rep_missing = run_map(&missing_gate);
        assert!(!rep_missing.ok);
        assert_eq!(rep_missing.errors()[0].key, ENV_STRATA_MTP_STOCH_TAU);

        let mut ok_gate = missing_gate;
        ok_gate.insert(ENV_STRATA_SPEC_PROB_GATE, "TOP");
        assert!(run_map(&ok_gate).ok);
    }

    #[test]
    fn rejects_2tier_vocab_with_q8_sm60() {
        let mut conflict = nominal_v0229_env();
        conflict.insert(ENV_STRATA_MTP_2TIER_VOCAB, "1");
        conflict.insert(ENV_STRATA_MTP_Q8_SM60, "1");
        let rep = run_map(&conflict);
        assert!(!rep.ok);
        assert_eq!(rep.errors()[0].key, ENV_STRATA_MTP_2TIER_VOCAB);
    }

    #[test]
    fn whitespace_only_values_treated_as_unset() {
        let mut env = nominal_v0229_env();
        env.insert(ENV_GPU_MAX_HW_QUEUES, "   ");
        env.insert(ENV_STRATA_DRIVE_TEMP, "\t");
        assert!(run_map(&env).ok);
    }

    #[test]
    fn verifies_linux_rocm102_invariants_and_ld_library_path() {
        let mut env = BTreeMap::new();
        env.insert(ENV_STRATA_HC_Q8, "0");
        env.insert(ENV_STRATA_HIP_GRAPH, "1");
        env.insert(ENV_STRATA_VERIFY_ASYNC_LAUNCH, "1");
        env.insert(ENV_ROCM_PATH, "/opt/rocm-10.2");
        env.insert(ENV_LD_LIBRARY_PATH, "/opt/rocm-10.2/lib:/usr/local/lib");
        let rep = verify_linux_rocm102_env_with(|k| env.get(k).map(|v| (*v).to_string()));
        assert!(rep.ok, "expected pass, got errors: {:?}", rep.errors());

        env.remove(ENV_LD_LIBRARY_PATH);
        let rep_missing_ld = verify_linux_rocm102_env_with(|k| env.get(k).map(|v| (*v).to_string()));
        assert!(!rep_missing_ld.ok);
        assert_eq!(rep_missing_ld.errors()[0].key, ENV_LD_LIBRARY_PATH);
    }
}
