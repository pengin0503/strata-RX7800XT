#![cfg(feature = "rx7800xt-custom")]

//! System tray health indicator, Japanese tooltip formatter, and unified 6-field
//! telemetry snapshot for RX 7800 XT (ADLX+DXGI / Linux sysfs -> HWiNFO64 -> unavailable).

use std::fs;
use std::path::{Path, PathBuf};

pub const AMD_VENDOR_ID_HEX: &str = "0x1002";
pub const RX7800XT_DEVICE_ID_HEX: &str = "0x747e";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum HealthLevel {
    Green,
    Yellow,
    Orange,
    Red,
}

impl HealthLevel {
    pub fn from_snapshot(s: &HealthSnapshot) -> Self {
        let t_mem = s.t_mem_c.filter(|v| v.is_finite());
        if s.reboot_required || !s.zero_ssd_ok || s.vram_used_mib > 14_500 {
            return Self::Red;
        }
        if let Some(temp) = t_mem {
            if temp >= 94.0 {
                return Self::Red;
            }
        }
        if s.vram_used_mib >= 13_824 {
            return Self::Orange;
        }
        if let Some(temp) = t_mem {
            if temp >= 90.0 {
                return Self::Orange;
            }
        }
        if s.vram_used_mib >= 13_000 || s.sdma_inflight > 0 {
            return Self::Yellow;
        }
        if let Some(temp) = t_mem {
            if temp >= 86.0 {
                return Self::Yellow;
            }
        }
        Self::Green
    }

    pub const fn ja_label(self) -> &'static str {
        match self {
            Self::Green => "正常",
            Self::Yellow => "注意",
            Self::Orange => "警告",
            Self::Red => "要対応",
        }
    }

    pub const fn icon_key(self) -> &'static str {
        match self {
            Self::Green => "green",
            Self::Yellow => "yellow",
            Self::Orange => "orange",
            Self::Red => "red",
        }
    }

    pub const fn ladder_name(self) -> &'static str {
        match self {
            Self::Green => "GREEN",
            Self::Yellow => "YELLOW",
            Self::Orange => "ORANGE",
            Self::Red => "RED",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct HealthSnapshot {
    pub vram_used_mib: u32,
    pub vram_budget_mib: u32,
    pub zero_ssd_ok: bool,
    pub sdma_inflight: u32,
    pub t_mem_c: Option<f32>,
    pub jpy_per_1m_out: Option<f32>,
    pub reboot_required: bool,
}

impl HealthSnapshot {
    pub const fn healthy_default() -> Self {
        Self {
            vram_used_mib: 0,
            vram_budget_mib: 14_848,
            zero_ssd_ok: true,
            sdma_inflight: 0,
            t_mem_c: None,
            jpy_per_1m_out: None,
            reboot_required: false,
        }
    }
}

fn write_tray_tooltip(out: &mut String, snapshot: &HealthSnapshot) {
    use std::fmt::Write as _;
    let level = HealthLevel::from_snapshot(snapshot);
    let used_gib = f64::from(snapshot.vram_used_mib) / 1024.0;
    let budget_gib = f64::from(snapshot.vram_budget_mib) / 1024.0;
    let ssd_text = if snapshot.zero_ssd_ok {
        "0-SSD OK"
    } else {
        "0-SSD 超過"
    };

    let _ = write!(
        out,
        "Strata RX 7800 XT [{}] | VRAM {:.2}/{:.2} GiB | {} | SDMA {}",
        level.ja_label(),
        used_gib,
        budget_gib,
        ssd_text,
        snapshot.sdma_inflight
    );
    if let Some(t_mem) = snapshot.t_mem_c.filter(|v| v.is_finite()) {
        let _ = write!(out, " | T_mem {:.1}°C", t_mem);
    }
    if let Some(jpy) = snapshot.jpy_per_1m_out.filter(|v| v.is_finite()) {
        let _ = write!(out, " | {:.2}円/1M出力", jpy);
    }
    if snapshot.reboot_required {
        out.push_str(" | 再起動推奨");
    }
}

pub fn format_tray_tooltip(snapshot: &HealthSnapshot) -> String {
    let mut out = String::with_capacity(128);
    write_tray_tooltip(&mut out, snapshot);
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TelemetrySource {
    AdlxDxgi,
    LinuxSysfs,
    Hwinfo64,
    Unavailable,
}

impl TelemetrySource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AdlxDxgi => "adlx+dxgi",
            Self::LinuxSysfs => "linux-sysfs",
            Self::Hwinfo64 => "hwinfo64",
            Self::Unavailable => "unavailable",
        }
    }
}

/// Unified 6-field telemetry contract shared with Zone-A Node host (`/api/rx7800xt/telemetry`).
#[derive(Debug, Clone, PartialEq)]
pub struct TelemetrySnapshot {
    pub source: TelemetrySource,
    pub tbp_watts: Option<f32>,
    pub t_mem_c: Option<f32>,
    pub vram_global_used_mib: u32,
    pub dxgi_budget_mib: u32,
    pub ladder_state: HealthLevel,
    pub session_jpy: f32,
}

pub trait TelemetryProvider {
    fn poll_snapshot(&mut self) -> TelemetrySnapshot;
}

impl TelemetrySnapshot {
    pub fn from_collector<P, F>(collector: &mut P, hwinfo: F) -> Self
    where
        P: TelemetryProvider,
        F: FnOnce() -> Option<Self>,
    {
        let primary = collector.poll_snapshot();
        if primary.source != TelemetrySource::Unavailable {
            return primary;
        }
        Self::from_providers(|| None, hwinfo)
    }

    pub fn from_providers<F1, F2>(adlx_dxgi: F1, hwinfo: F2) -> Self
    where
        F1: FnOnce() -> Option<Self>,
        F2: FnOnce() -> Option<Self>,
    {
        if let Some(snap) = adlx_dxgi() {
            return Self {
                source: TelemetrySource::AdlxDxgi,
                ..snap
            };
        }
        if let Some(snap) = hwinfo() {
            return Self {
                source: TelemetrySource::Hwinfo64,
                ..snap
            };
        }
        Self {
            source: TelemetrySource::Unavailable,
            tbp_watts: None,
            t_mem_c: None,
            vram_global_used_mib: 0,
            dxgi_budget_mib: 14_848,
            ladder_state: HealthLevel::Green,
            session_jpy: 0.0,
        }
    }

    pub fn to_json_string(&self) -> String {
        use std::fmt::Write as _;
        let jpy = if self.session_jpy.is_finite() {
            self.session_jpy
        } else {
            0.0
        };
        let mut out = String::with_capacity(160);
        let _ = write!(out, "{{\"source\":\"{}\",\"tbp_watts\":", self.source.as_str());
        match self.tbp_watts {
            Some(v) if v.is_finite() => {
                let _ = write!(out, "{:.2}", v);
            }
            _ => out.push_str("null"),
        }
        out.push_str(",\"t_mem_c\":");
        match self.t_mem_c {
            Some(v) if v.is_finite() => {
                let _ = write!(out, "{:.2}", v);
            }
            _ => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"vram_global_used_mib\":{},\"dxgi_budget_mib\":{},\"ladder_state\":\"{}\",\"session_jpy\":{:.4}}}",
            self.vram_global_used_mib,
            self.dxgi_budget_mib,
            self.ladder_state.ladder_name(),
            jpy
        );
        out
    }
}

impl From<&TelemetrySnapshot> for HealthSnapshot {
    fn from(t: &TelemetrySnapshot) -> Self {
        Self {
            vram_used_mib: t.vram_global_used_mib,
            vram_budget_mib: t.dxgi_budget_mib,
            zero_ssd_ok: true,
            sdma_inflight: 0,
            t_mem_c: t.t_mem_c.filter(|v| v.is_finite()),
            jpy_per_1m_out: None,
            reboot_required: false,
        }
    }
}

pub fn format_tray_tooltip_telemetry(t: &TelemetrySnapshot) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(192);
    write_tray_tooltip(&mut out, &HealthSnapshot::from(t));
    if let Some(w) = t.tbp_watts.filter(|v| v.is_finite()) {
        let _ = write!(out, " | TBP {:.0}W", w);
    }
    let jpy = if t.session_jpy.is_finite() {
        t.session_jpy
    } else {
        0.0
    };
    let _ = write!(out, " | 累計 {:.2}円", jpy);
    out
}

/// Locate the discrete RX 7800 XT (`0x1002:0x747e`) DRM card under `<sys_root>/class/drm/card*`,
/// strictly ignoring integrated GPUs such as the Ryzen 7 9700X iGPU.
pub fn find_rx7800xt_drm_card(sys_root: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(sys_root.join("class/drm")).ok()?;
    let mut cards: Vec<(u32, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else { continue };
        let Some(rest) = name.strip_prefix("card") else { continue };
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(idx) = rest.parse::<u32>() else { continue };
        cards.push((idx, entry.path()));
    }
    cards.sort_by_key(|(idx, _)| *idx);
    for (_, card_path) in cards {
        let mut dev = card_path.join("device");
        dev.push("vendor");
        let is_amd = fs::read_to_string(&dev)
            .ok()
            .map_or(false, |v| v.trim().eq_ignore_ascii_case(AMD_VENDOR_ID_HEX));
        dev.pop();
        if !is_amd {
            continue;
        }
        dev.push("device");
        let is_7800xt = fs::read_to_string(&dev)
            .ok()
            .map_or(false, |d| d.trim().eq_ignore_ascii_case(RX7800XT_DEVICE_ID_HEX));
        if is_7800xt {
            return Some(card_path);
        }
    }
    None
}

const HWMON_TEMP_FILES: [(&str, &str); 8] = [
    ("temp1_label", "temp1_input"),
    ("temp2_label", "temp2_input"),
    ("temp3_label", "temp3_input"),
    ("temp4_label", "temp4_input"),
    ("temp5_label", "temp5_input"),
    ("temp6_label", "temp6_input"),
    ("temp7_label", "temp7_input"),
    ("temp8_label", "temp8_input"),
];

fn read_hwmon_power_and_mem_temp(dev_dir: &Path) -> (Option<f32>, Option<f32>) {
    let Ok(hwmons) = fs::read_dir(dev_dir.join("hwmon")) else {
        return (None, None);
    };
    let mut tbp_watts: Option<f32> = None;
    let mut t_mem_c: Option<f32> = None;
    for entry in hwmons.flatten() {
        let mut path = entry.path();
        if tbp_watts.is_none() {
            let mut zero_fallback: Option<f32> = None;
            for power_file in ["power1_average", "power1_input"] {
                path.push(power_file);
                let read = fs::read_to_string(&path);
                path.pop();
                if let Ok(raw) = read {
                    if let Ok(uw) = raw.trim().parse::<u64>() {
                        let w = (uw as f64 / 1_000_000.0) as f32;
                        if w.is_finite() && w > 0.0 && w <= 1_000.0 {
                            tbp_watts = Some(w);
                            break;
                        } else if uw == 0 && zero_fallback.is_none() {
                            zero_fallback = Some(0.0);
                        }
                    }
                }
            }
            if tbp_watts.is_none() {
                tbp_watts = zero_fallback;
            }
        }
        if t_mem_c.is_none() {
            for &(label_file, input_file) in &HWMON_TEMP_FILES {
                path.push(label_file);
                let label_res = fs::read_to_string(&path);
                path.pop();
                let Ok(label) = label_res else { continue };
                let trimmed = label.trim();
                if trimmed.eq_ignore_ascii_case("mem") || trimmed.eq_ignore_ascii_case("memory") {
                    path.push(input_file);
                    let raw_res = fs::read_to_string(&path);
                    path.pop();
                    if let Ok(raw) = raw_res {
                        if let Ok(mc) = raw.trim().parse::<i64>() {
                            let c = (mc as f64 / 1_000.0) as f32;
                            if c.is_finite() && c > 0.0 && c <= 150.0 {
                                t_mem_c = Some(c);
                                break;
                            }
                        }
                    }
                }
            }
        }
        if tbp_watts.is_some() && t_mem_c.is_some() {
            break;
        }
    }
    (tbp_watts, t_mem_c)
}

fn read_sysfs_mib(path: &Path) -> Option<u32> {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|b| u32::try_from(b / (1024 * 1024)).unwrap_or(u32::MAX))
}

/// Non-blocking Linux sysfs telemetry poll targeting exclusively the discrete RX 7800 XT (`0x747e`).
pub fn read_linux_sysfs_telemetry(sys_root: &Path) -> Option<TelemetrySnapshot> {
    let card = find_rx7800xt_drm_card(sys_root)?;
    let mut dev = card.join("device");
    dev.push("mem_info_vram_used");
    let used_mib = read_sysfs_mib(&dev).unwrap_or(0);
    dev.pop();
    dev.push("mem_info_vram_total");
    let total_mib = read_sysfs_mib(&dev).unwrap_or(16_384);
    dev.pop();
    let (tbp_watts, t_mem_c) = read_hwmon_power_and_mem_temp(&dev);
    let health = HealthSnapshot {
        vram_used_mib: used_mib,
        vram_budget_mib: total_mib,
        zero_ssd_ok: true,
        sdma_inflight: 0,
        t_mem_c,
        jpy_per_1m_out: None,
        reboot_required: false,
    };
    Some(TelemetrySnapshot {
        source: TelemetrySource::LinuxSysfs,
        tbp_watts,
        t_mem_c,
        vram_global_used_mib: used_mib,
        dxgi_budget_mib: total_mib,
        ladder_state: HealthLevel::from_snapshot(&health),
        session_jpy: 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockProvider(TelemetrySnapshot);

    impl TelemetryProvider for MockProvider {
        fn poll_snapshot(&mut self) -> TelemetrySnapshot {
            self.0.clone()
        }
    }

    #[test]
    fn classifies_green_and_formats_ja_tooltip() {
        let snap = HealthSnapshot {
            vram_used_mib: 12_288,
            vram_budget_mib: 14_848,
            zero_ssd_ok: true,
            sdma_inflight: 0,
            t_mem_c: Some(74.5),
            jpy_per_1m_out: Some(13.30),
            reboot_required: false,
        };
        assert_eq!(HealthLevel::from_snapshot(&snap), HealthLevel::Green);
        let tip = format_tray_tooltip(&snap);
        assert!(tip.contains("Strata RX 7800 XT [正常]"));
        assert!(tip.contains("VRAM 12.00/14.50 GiB"));
        assert!(tip.contains("13.30円/1M出力"));
    }

    #[test]
    fn classifies_all_ladder_levels_and_labels() {
        let mut yellow_sdma = HealthSnapshot::healthy_default();
        yellow_sdma.sdma_inflight = 1;
        assert_eq!(HealthLevel::from_snapshot(&yellow_sdma), HealthLevel::Yellow);
        assert_eq!(HealthLevel::Yellow.ja_label(), "注意");
        assert_eq!(HealthLevel::Yellow.icon_key(), "yellow");
        assert_eq!(HealthLevel::Yellow.ladder_name(), "YELLOW");

        let mut orange_vram = HealthSnapshot::healthy_default();
        orange_vram.vram_used_mib = 13_824;
        assert_eq!(HealthLevel::from_snapshot(&orange_vram), HealthLevel::Orange);
        assert_eq!(HealthLevel::Orange.ja_label(), "警告");
        assert_eq!(HealthLevel::Orange.icon_key(), "orange");
        assert_eq!(HealthLevel::Orange.ladder_name(), "ORANGE");

        let mut red_reboot = HealthSnapshot::healthy_default();
        red_reboot.reboot_required = true;
        assert_eq!(HealthLevel::from_snapshot(&red_reboot), HealthLevel::Red);
        assert!(format_tray_tooltip(&red_reboot).contains("再起動推奨"));
        assert_eq!(HealthLevel::Red.ja_label(), "要対応");
        assert_eq!(HealthLevel::Red.icon_key(), "red");
        assert_eq!(HealthLevel::Red.ladder_name(), "RED");
    }

    #[test]
    fn classifies_red_on_zero_ssd_or_thermal() {
        let mut ssd_bad = HealthSnapshot::healthy_default();
        ssd_bad.zero_ssd_ok = false;
        assert_eq!(HealthLevel::from_snapshot(&ssd_bad), HealthLevel::Red);
        assert!(format_tray_tooltip(&ssd_bad).contains("0-SSD 超過"));

        let mut hot = HealthSnapshot::healthy_default();
        hot.t_mem_c = Some(94.0);
        assert_eq!(HealthLevel::from_snapshot(&hot), HealthLevel::Red);
    }

    #[test]
    fn telemetry_fallback_and_json_contract() {
        let snap = TelemetrySnapshot::from_providers(
            || None,
            || {
                Some(TelemetrySnapshot {
                    source: TelemetrySource::Hwinfo64,
                    tbp_watts: Some(180.0),
                    t_mem_c: Some(82.0),
                    vram_global_used_mib: 12_000,
                    dxgi_budget_mib: 14_848,
                    ladder_state: HealthLevel::Green,
                    session_jpy: 1.25,
                })
            },
        );
        assert_eq!(snap.source, TelemetrySource::Hwinfo64);
        let js = snap.to_json_string();
        assert!(js.contains("\"source\":\"hwinfo64\""));
        assert!(js.contains("\"tbp_watts\":180.00"));
        assert!(format_tray_tooltip_telemetry(&snap).contains("TBP 180W"));
    }

    #[test]
    fn collector_falls_back_when_unavailable_and_sanitizes_nan_json() {
        let mut unavail = MockProvider(TelemetrySnapshot::from_providers(|| None, || None));
        let fallback = TelemetrySnapshot::from_collector(&mut unavail, || None);
        assert_eq!(fallback.source, TelemetrySource::Unavailable);

        let mut active = MockProvider(TelemetrySnapshot {
            source: TelemetrySource::AdlxDxgi,
            tbp_watts: Some(f32::NAN),
            t_mem_c: Some(f32::INFINITY),
            vram_global_used_mib: 10_000,
            dxgi_budget_mib: 14_848,
            ladder_state: HealthLevel::Green,
            session_jpy: f32::NAN,
        });
        let primary = TelemetrySnapshot::from_collector(&mut active, || None);
        assert_eq!(primary.source, TelemetrySource::AdlxDxgi);
        let js = primary.to_json_string();
        assert!(js.contains("\"tbp_watts\":null"));
        assert!(js.contains("\"t_mem_c\":null"));
        assert!(js.contains("\"session_jpy\":0.0000"));
    }

    #[test]
    fn non_finite_t_mem_does_not_falsely_escalate_health_level() {
        let mut snap = HealthSnapshot::healthy_default();
        snap.t_mem_c = Some(f32::INFINITY);
        assert_eq!(HealthLevel::from_snapshot(&snap), HealthLevel::Green);
    }

    #[test]
    fn linux_sysfs_telemetry_picks_rx7800xt_and_ignores_igpu() {
        let root = std::env::temp_dir().join(format!("strata-ht-sysfs-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let igpu = root.join("class/drm/card0/device");
        fs::create_dir_all(&igpu).unwrap();
        fs::write(igpu.join("vendor"), "0x1002\n").unwrap();
        fs::write(igpu.join("device"), "0x164e\n").unwrap();

        let dgpu = root.join("class/drm/card1/device");
        let hwmon = dgpu.join("hwmon/hwmon3");
        fs::create_dir_all(&hwmon).unwrap();
        fs::write(dgpu.join("vendor"), "0x1002\n").unwrap();
        fs::write(dgpu.join("device"), "0x747e\n").unwrap();
        fs::write(dgpu.join("mem_info_vram_used"), (12_288u64 * 1024 * 1024).to_string()).unwrap();
        fs::write(dgpu.join("mem_info_vram_total"), (16_384u64 * 1024 * 1024).to_string()).unwrap();
        fs::write(hwmon.join("power1_average"), "195000000\n").unwrap();
        fs::write(hwmon.join("temp3_label"), "mem\n").unwrap();
        fs::write(hwmon.join("temp3_input"), "80000\n").unwrap();

        let snap = read_linux_sysfs_telemetry(&root).expect("rx7800xt sysfs snapshot");
        assert_eq!(snap.source, TelemetrySource::LinuxSysfs);
        assert_eq!(snap.vram_global_used_mib, 12_288);
        assert_eq!(snap.dxgi_budget_mib, 16_384);
        assert_eq!(snap.tbp_watts, Some(195.0));
        assert_eq!(snap.t_mem_c, Some(80.0));
        assert_eq!(snap.ladder_state, HealthLevel::Green);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn linux_sysfs_falls_back_from_zero_power_average_to_power_input() {
        let root = std::env::temp_dir().join(format!("strata-ht-pwr-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dgpu = root.join("class/drm/card1/device");
        let hwmon = dgpu.join("hwmon/hwmon1");
        fs::create_dir_all(&hwmon).unwrap();
        fs::write(dgpu.join("vendor"), "0x1002
").unwrap();
        fs::write(dgpu.join("device"), "0x747e
").unwrap();
        fs::write(hwmon.join("power1_average"), "0
").unwrap();
        fs::write(hwmon.join("power1_input"), "182500000
").unwrap();
        fs::write(hwmon.join("temp1_label"), "junction
").unwrap();
        fs::write(hwmon.join("temp1_input"), "95000
").unwrap();
        fs::write(hwmon.join("temp2_label"), "memory
").unwrap();
        fs::write(hwmon.join("temp2_input"), "78000
").unwrap();

        let snap = read_linux_sysfs_telemetry(&root).expect("rx7800xt power fallback snapshot");
        assert_eq!(snap.tbp_watts, Some(182.5));
        assert_eq!(snap.t_mem_c, Some(78.0));
        assert_eq!(snap.ladder_state, HealthLevel::Green);
        let _ = fs::remove_dir_all(&root);
    }
}
