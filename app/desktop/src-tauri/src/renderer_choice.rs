//! Linux: whether the window turns WebKitGTK's DMA-BUF renderer off (#5417).
//!
//! WebKitGTK's DMA-BUF renderer shows a blank or crashing window on several NVIDIA + Wayland desktops (tauri-apps/tauri#9394)
//! and on some virtual GPUs. `WEBKIT_DISABLE_DMABUF_RENDERER=1` avoids that, but it turns hardware acceleration off for the
//! whole window: every repaint is a full frame in shared memory, and on a 4K Radeon desktop typing and scrolling ran in slow
//! motion. So it is set only where it is needed: when the NVIDIA driver is loaded, or when a graphics device is driven by
//! anything other than the AMD and Intel drivers whose DMA-BUF path works (a virtual GPU, an unknown driver, nothing
//! readable). Anyone who set the variable themselves keeps their choice; that check stays at the caller.
#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use std::fs;
use std::path::Path;

/// Kernel drivers whose DMA-BUF renderer works in WebKitGTK.
const DMABUF_OK: &[&str] = &["amdgpu", "radeon", "i915", "xe"];

/// The decision from what the system shows: `nvidia` = the NVIDIA kernel module is loaded; `drivers` = the kernel driver of
/// each DRM card. Turn the DMA-BUF renderer off unless every card is driven by a driver it works with and NVIDIA is absent.
pub fn disable_dmabuf(nvidia: bool, drivers: &[String]) -> bool {
    nvidia || drivers.is_empty() || drivers.iter().any(|d| !DMABUF_OK.contains(&d.as_str()))
}

/// The DRM cards' kernel drivers under `sys` (`/sys` on a real system): the name the link `class/drm/cardN/device/driver`
/// points to. Connector entries (`card0-DP-1`) and render nodes are not cards.
pub fn drm_drivers(sys: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(sys.join("class/drm")) else { return out };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix("card") else { continue };
        if rest.is_empty() || !rest.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let driver = entry.path().join("device/driver");
        let target = fs::read_link(&driver).ok().and_then(|t| t.file_name().map(|n| n.to_string_lossy().into_owned()));
        // A card whose driver cannot be read counts as unknown, so the safe renderer stays.
        out.push(target.unwrap_or_default());
    }
    out.sort();
    out
}

/// The NVIDIA kernel module is loaded (`/sys/module/nvidia`).
pub fn nvidia_loaded(sys: &Path) -> bool {
    sys.join("module/nvidia").is_dir()
}

/// AMD PCI vendor ID (`0x1002`) and discrete RX 7800 XT (Navi 32 / `gfx1101`) PCI device ID (`0x747e`).
pub const AMD_PCI_VENDOR_ID: u16 = 0x1002;
pub const RX7800XT_PCI_DEVICE_ID: u16 = 0x747e;
const DISCRETE_VRAM_MIN_BYTES: u64 = 4 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrmCardInfo {
    pub card_name: String,
    pub driver: String,
    pub vendor_id: Option<u16>,
    pub device_id: Option<u16>,
    pub vram_total_bytes: Option<u64>,
    pub boot_vga: bool,
}

fn parse_hex_u16(text: &str) -> Option<u16> {
    let trimmed = text.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    u16::from_str_radix(hex, 16).ok()
}

/// Enumerate `/sys/class/drm/cardN` devices (ignoring connector entries and `renderD*`),
/// sorted deterministically by numeric card index.
pub fn enumerate_drm_cards(sys: &Path) -> Vec<DrmCardInfo> {
    let mut indexed: Vec<(u32, DrmCardInfo)> = Vec::new();
    let Ok(entries) = fs::read_dir(sys.join("class/drm")) else { return Vec::new() };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix("card") else { continue };
        if rest.is_empty() || !rest.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let Ok(card_idx) = rest.parse::<u32>() else { continue };
        let dev = entry.path().join("device");
        let driver = fs::read_link(dev.join("driver"))
            .ok()
            .and_then(|t| t.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_default();
        let vendor_id = fs::read_to_string(dev.join("vendor")).ok().and_then(|s| parse_hex_u16(&s));
        let device_id = fs::read_to_string(dev.join("device")).ok().and_then(|s| parse_hex_u16(&s));
        let vram_total_bytes = fs::read_to_string(dev.join("mem_info_vram_total"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());
        let boot_vga = fs::read_to_string(dev.join("boot_vga"))
            .ok()
            .map(|s| s.trim() == "1")
            .unwrap_or(false);
        indexed.push((
            card_idx,
            DrmCardInfo {
                card_name: name,
                driver,
                vendor_id,
                device_id,
                vram_total_bytes,
                boot_vga,
            },
        ));
    }
    indexed.sort_by_key(|(idx, _)| *idx);
    indexed.into_iter().map(|(_, info)| info).collect()
}

/// Dual-GPU Linux filter: selects the discrete RX 7800 XT (`0x1002:0x747e`) and ignores
/// integrated GPUs such as the Ryzen 7 9700X iGPU. Falls back to the largest-VRAM discrete
/// `amdgpu` card (>= 4 GiB) if `0x747e` is not present.
pub fn select_discrete_rx7800xt(sys: &Path) -> Option<DrmCardInfo> {
    let amd_cards: Vec<DrmCardInfo> = enumerate_drm_cards(sys)
        .into_iter()
        .filter(|c| c.driver == "amdgpu" && c.vendor_id == Some(AMD_PCI_VENDOR_ID))
        .collect();
    if let Some(exact) = amd_cards.iter().find(|c| c.device_id == Some(RX7800XT_PCI_DEVICE_ID)) {
        return Some(exact.clone());
    }
    amd_cards
        .into_iter()
        .filter(|c| c.vram_total_bytes.unwrap_or(0) >= DISCRETE_VRAM_MIN_BYTES)
        .max_by_key(|c| c.vram_total_bytes.unwrap_or(0))
}

/// The whole decision for the system under `sys`.
pub fn disable_dmabuf_here(sys: &Path) -> bool {
    disable_dmabuf(nvidia_loaded(sys), &drm_drivers(sys))
}

/// Session-aware WebKitGTK DMA-BUF decision for Wayland, X11, and headless/Xvfb sessions.
/// Keeps hardware acceleration enabled on Ubuntu 24.04.5 LTS Wayland/X11 with AMD `amdgpu`
/// (including dual-GPU RX 7800 XT + Ryzen 7 9700X), while disabling DMA-BUF when NVIDIA,
/// virtual/unknown GPUs, or headless sessions without Wayland/X11 display sockets are detected.
pub fn disable_dmabuf_for_session(
    sys: &Path,
    session_type: Option<&str>,
    wayland_display: Option<&str>,
    display: Option<&str>,
) -> bool {
    let has_wayland = wayland_display.map(|v| !v.trim().is_empty()).unwrap_or(false);
    let has_x11 = display.map(|v| !v.trim().is_empty()).unwrap_or(false);
    let is_tty_or_headless = matches!(
        session_type.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("tty" | "unspecified")
    ) || (!has_wayland && !has_x11);
    if is_tty_or_headless {
        return true;
    }
    disable_dmabuf_here(sys)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(names: &[&str]) -> Vec<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn radeon_and_intel_keep_hardware_acceleration() {
        assert!(!disable_dmabuf(false, &v(&["amdgpu"])));
        assert!(!disable_dmabuf(false, &v(&["i915"])));
        assert!(!disable_dmabuf(false, &v(&["amdgpu", "i915"])));
        assert!(!disable_dmabuf(false, &v(&["xe"])));
    }

    #[test]
    fn nvidia_virtual_unknown_or_unreadable_keep_the_safe_renderer() {
        assert!(disable_dmabuf(true, &v(&["amdgpu"])), "a hybrid laptop with the NVIDIA driver loaded");
        assert!(disable_dmabuf(false, &v(&["nouveau"])));
        assert!(disable_dmabuf(false, &v(&["virtio-pci"])));
        assert!(disable_dmabuf(false, &v(&["vmwgfx"])));
        assert!(disable_dmabuf(false, &v(&["amdgpu", ""])), "one card without a readable driver");
        assert!(disable_dmabuf(false, &[]), "no card readable at all");
    }

    #[cfg(unix)]
    #[test]
    fn reads_the_cards_drivers_from_sysfs() {
        use std::os::unix::fs::symlink;
        let root = std::env::temp_dir().join(format!("strata-drm-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        for (card, driver) in [("card0", "amdgpu"), ("card1", "i915")] {
            let dev = root.join("class/drm").join(card).join("device");
            fs::create_dir_all(&dev).unwrap();
            fs::create_dir_all(root.join("bus/pci/drivers").join(driver)).unwrap();
            symlink(root.join("bus/pci/drivers").join(driver), dev.join("driver")).unwrap();
        }
        fs::create_dir_all(root.join("class/drm/card0-DP-1")).unwrap();
        fs::create_dir_all(root.join("class/drm/renderD128")).unwrap();
        assert_eq!(drm_drivers(&root), v(&["amdgpu", "i915"]));
        assert!(!disable_dmabuf_here(&root));
        fs::create_dir_all(root.join("module/nvidia")).unwrap();
        assert!(disable_dmabuf_here(&root));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn an_unreadable_sysfs_keeps_the_safe_renderer() {
        let root = std::env::temp_dir().join(format!("strata-drm-none-{}", std::process::id()));
        assert!(drm_drivers(&root).is_empty());
        assert!(disable_dmabuf_here(&root));
    }

    #[cfg(unix)]
    #[test]
    fn selects_discrete_rx7800xt_and_ignores_ryzen_igpu() {
        use std::os::unix::fs::symlink;
        let root = std::env::temp_dir().join(format!("strata-drm-dual-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("bus/pci/drivers/amdgpu")).unwrap();
        // card0: Ryzen 7 9700X iGPU (512 MiB UMA)
        let igpu = root.join("class/drm/card0/device");
        fs::create_dir_all(&igpu).unwrap();
        symlink(root.join("bus/pci/drivers/amdgpu"), igpu.join("driver")).unwrap();
        fs::write(igpu.join("vendor"), "0x1002\n").unwrap();
        fs::write(igpu.join("device"), "0x164e\n").unwrap();
        fs::write(igpu.join("mem_info_vram_total"), "536870912\n").unwrap();
        // card1: RX 7800 XT (0x747e, 16 GiB VRAM)
        let dgpu = root.join("class/drm/card1/device");
        fs::create_dir_all(&dgpu).unwrap();
        symlink(root.join("bus/pci/drivers/amdgpu"), dgpu.join("driver")).unwrap();
        fs::write(dgpu.join("vendor"), "0x1002\n").unwrap();
        fs::write(dgpu.join("device"), "0x747e\n").unwrap();
        fs::write(dgpu.join("mem_info_vram_total"), "17179869184\n").unwrap();

        let selected = select_discrete_rx7800xt(&root).expect("RX 7800 XT selected");
        assert_eq!(selected.card_name, "card1");
        assert_eq!(selected.device_id, Some(RX7800XT_PCI_DEVICE_ID));
        assert!(!disable_dmabuf_for_session(&root, Some("wayland"), Some("wayland-0"), Some(":0")));
        assert!(!disable_dmabuf_for_session(&root, Some("x11"), None, Some(":0")));
        assert!(disable_dmabuf_for_session(&root, Some("tty"), None, None));
        let _ = fs::remove_dir_all(&root);
    }
}
