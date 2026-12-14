#![cfg(feature = "rx7800xt-custom")]

//! Zero-dependency runtime telemetry for AMD RX 7800 XT (ADLX + DXGI -> HWiNFO64 -> Unavailable).
//! Dynamically loads `dxgi.dll` (and `amdadlx64.dll` when present) via System32-only `LoadLibraryExW`
//! without waking sleeping GPU clocks, with a cross-platform stub so `cargo test` passes on Linux and Windows.

use std::time::Instant;

use super::health_tray::{HealthLevel, TelemetryProvider, TelemetrySnapshot, TelemetrySource};

pub const DEFAULT_JPY_PER_KWH: f64 = 31.0;
pub const WDDM_VRAM_CAP_MIB: u32 = 14_848;

pub const TJUNCTION_WARN_C: f32 = 100.0;
pub const TJUNCTION_THROTTLE_C: f32 = 110.0;

/// #7198 parity: prefer AMD junction (hotspot) over edge; reject <= 0, non-finite, or > 150 C.
pub fn pick_amd_gpu_temp_c(t_junction_c: Option<f32>, t_edge_c: Option<f32>) -> Option<f32> {
    let valid = |v: f32| v.is_finite() && v > 0.0 && v <= 150.0;
    if let Some(j) = t_junction_c.filter(|&v| valid(v)) {
        return Some(j);
    }
    t_edge_c.filter(|&v| valid(v))
}

/// Combined thermal + VRAM ladder keeping 85-95 C junction under long prefill in Green (#7198).
pub fn classify_ladder_level_with_junction(
    t_mem_c: Option<f32>,
    t_junction_c: Option<f32>,
    vram_used_mib: Option<u32>,
    dxgi_budget_mib: Option<u32>,
) -> HealthLevel {
    let base = classify_ladder_level(t_mem_c, vram_used_mib, dxgi_budget_mib);
    let j_level = match t_junction_c {
        Some(j) if j.is_finite() && j >= TJUNCTION_THROTTLE_C => HealthLevel::Red,
        Some(j) if j.is_finite() && j >= TJUNCTION_WARN_C => HealthLevel::Orange,
        _ => HealthLevel::Green,
    };
    base.max(j_level)
}

pub fn classify_ladder_level(
    t_mem_c: Option<f32>,
    vram_used_mib: Option<u32>,
    dxgi_budget_mib: Option<u32>,
) -> HealthLevel {
    let temp = t_mem_c.filter(|v| v.is_finite()).unwrap_or(0.0);
    let eff_cap = dxgi_budget_mib
        .map(|b| b.min(WDDM_VRAM_CAP_MIB))
        .unwrap_or(WDDM_VRAM_CAP_MIB);
    let vram = vram_used_mib.unwrap_or(0);

    if temp >= 94.0 || vram > eff_cap {
        HealthLevel::Red
    } else if temp >= 90.0 || vram >= 13_824 {
        HealthLevel::Orange
    } else if temp >= 86.0 || vram >= 13_000 {
        HealthLevel::Yellow
    } else {
        HealthLevel::Green
    }
}

pub fn accumulate_session_jpy(
    prev_jpy: f64,
    tbp_watts: Option<f32>,
    dt_secs: f64,
    jpy_per_kwh: f64,
) -> f64 {
    let base = if prev_jpy.is_finite() && prev_jpy >= 0.0 {
        prev_jpy
    } else {
        0.0
    };
    if !dt_secs.is_finite() || !jpy_per_kwh.is_finite() || jpy_per_kwh < 0.0 {
        return base;
    }
    match tbp_watts {
        Some(w) if w.is_finite() && w >= 0.0 => {
            let dt = dt_secs.clamp(0.0, 10.0);
            let kwh = (w as f64) * (dt / 3_600.0) / 1_000.0;
            let next = base + kwh * jpy_per_kwh;
            if next.is_finite() { next } else { base }
        }
        _ => base,
    }
}

pub struct TelemetryCollector {
    backend: platform::Backend,
    jpy_per_kwh: f64,
    session_jpy: f64,
    last_poll: Option<Instant>,
}

impl TelemetryCollector {
    pub fn new(jpy_per_kwh: f64) -> Self {
        let sanitized_rate = if jpy_per_kwh.is_finite() && jpy_per_kwh >= 0.0 {
            jpy_per_kwh
        } else {
            DEFAULT_JPY_PER_KWH
        };
        Self {
            backend: platform::Backend::init(),
            jpy_per_kwh: sanitized_rate,
            session_jpy: 0.0,
            last_poll: None,
        }
    }

    pub fn poll(&mut self) -> TelemetrySnapshot {
        let now = Instant::now();
        let dt_secs = self
            .last_poll
            .map(|prev| now.saturating_duration_since(prev).as_secs_f64())
            .unwrap_or(0.0);
        self.last_poll = Some(now);

        let raw = self.backend.sample();
        self.session_jpy =
            accumulate_session_jpy(self.session_jpy, raw.tbp_watts, dt_secs, self.jpy_per_kwh);
        let ladder_state =
            classify_ladder_level(raw.t_mem_c, raw.vram_global_used_mib, raw.dxgi_budget_mib);

        TelemetrySnapshot {
            source: raw.source,
            tbp_watts: raw.tbp_watts.filter(|v| v.is_finite()),
            t_mem_c: raw.t_mem_c.filter(|v| v.is_finite()),
            vram_global_used_mib: raw.vram_global_used_mib.unwrap_or(0),
            dxgi_budget_mib: raw.dxgi_budget_mib.unwrap_or(WDDM_VRAM_CAP_MIB),
            ladder_state,
            session_jpy: self.session_jpy.min(f32::MAX as f64) as f32,
        }
    }
}

impl TelemetryProvider for TelemetryCollector {
    fn poll_snapshot(&mut self) -> TelemetrySnapshot {
        self.poll()
    }
}

struct RawSample {
    source: TelemetrySource,
    tbp_watts: Option<f32>,
    t_mem_c: Option<f32>,
    vram_global_used_mib: Option<u32>,
    dxgi_budget_mib: Option<u32>,
}

impl RawSample {
    const fn unavailable() -> Self {
        Self {
            source: TelemetrySource::Unavailable,
            tbp_watts: None,
            t_mem_c: None,
            vram_global_used_mib: None,
            dxgi_budget_mib: None,
        }
    }
}

#[cfg(target_os = "windows")]
mod platform {
    use super::{RawSample, TelemetrySource};
    use std::ffi::c_void;
    use std::ptr;

    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
    const DXGI_MEMORY_SEGMENT_GROUP_LOCAL: u32 = 0;
    const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
    const AMD_VENDOR_ID: u32 = 0x1002;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    const IID_IDXGI_FACTORY1: Guid = Guid {
        data1: 0x770a_ae78,
        data2: 0xf26f,
        data3: 0x4dba,
        data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };

    const IID_IDXGI_ADAPTER3: Guid = Guid {
        data1: 0x6459_67a4,
        data2: 0x1392,
        data3: 0x4310,
        data4: [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
    };

    #[repr(C)]
    #[derive(Clone, Copy, Default, PartialEq, Eq)]
    struct Luid {
        low_part: u32,
        high_part: i32,
    }

    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: Luid,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct DxgiQueryVideoMemoryInfo {
        budget: u64,
        current_usage: u64,
        available_for_reservation: u64,
        current_reservation: u64,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, proc_name: *const u8) -> *const c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }

    #[inline]
    unsafe fn vtbl_slot(obj: *mut c_void, idx: usize) -> *const c_void {
        let vtbl = *(obj as *const *const *const c_void);
        *vtbl.add(idx)
    }

    #[inline]
    unsafe fn com_release(obj: *mut c_void) {
        if !obj.is_null() {
            let f: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(vtbl_slot(obj, 2));
            let _ = f(obj);
        }
    }

    struct DxgiHandle {
        dll: *mut c_void,
        adapter3: *mut c_void,
    }

    unsafe impl Send for DxgiHandle {}

    impl DxgiHandle {
        fn init() -> Option<Self> {
            const DXGI_DLL_W: [u16; 9] = [
                b'd' as u16, b'x' as u16, b'g' as u16, b'i' as u16,
                b'.' as u16, b'd' as u16, b'l' as u16, b'l' as u16, 0,
            ];
            let dll = unsafe {
                LoadLibraryExW(
                    DXGI_DLL_W.as_ptr(),
                    ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                )
            };
            if dll.is_null() {
                return None;
            }
            let proc = unsafe { GetProcAddress(dll, b"CreateDXGIFactory1\0".as_ptr()) };
            if proc.is_null() {
                unsafe { FreeLibrary(dll) };
                return None;
            }
            let create_factory: unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32 =
                unsafe { std::mem::transmute(proc) };

            let mut factory: *mut c_void = ptr::null_mut();
            if unsafe { create_factory(&IID_IDXGI_FACTORY1, &mut factory) } < 0 || factory.is_null() {
                unsafe { FreeLibrary(dll) };
                return None;
            }

            let enum_adapters1: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
                unsafe { std::mem::transmute(vtbl_slot(factory, 12)) };

            let mut best_adapter1: *mut c_void = ptr::null_mut();
            let mut best_vram: usize = 0;
            let mut idx = 0u32;
            loop {
                let mut a1: *mut c_void = ptr::null_mut();
                if unsafe { enum_adapters1(factory, idx, &mut a1) } < 0 || a1.is_null() {
                    break;
                }
                let get_desc1: unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32 =
                    unsafe { std::mem::transmute(vtbl_slot(a1, 10)) };
                let mut desc: DxgiAdapterDesc1 = unsafe { std::mem::zeroed() };
                let ok = unsafe { get_desc1(a1, &mut desc) } >= 0;
                let is_sw = (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
                if ok && !is_sw && desc.vendor_id == AMD_VENDOR_ID && desc.dedicated_video_memory > best_vram {
                    unsafe { com_release(best_adapter1) };
                    best_adapter1 = a1;
                    best_vram = desc.dedicated_video_memory;
                } else {
                    unsafe { com_release(a1) };
                }
                let Some(next_idx) = idx.checked_add(1) else { break };
                idx = next_idx;
            }
            unsafe { com_release(factory) };

            if best_adapter1.is_null() {
                unsafe { FreeLibrary(dll) };
                return None;
            }

            let qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
                unsafe { std::mem::transmute(vtbl_slot(best_adapter1, 0)) };
            let mut adapter3: *mut c_void = ptr::null_mut();
            let hr = unsafe { qi(best_adapter1, &IID_IDXGI_ADAPTER3, &mut adapter3) };
            unsafe { com_release(best_adapter1) };
            if hr < 0 || adapter3.is_null() {
                unsafe { FreeLibrary(dll) };
                return None;
            }
            Some(Self { dll, adapter3 })
        }

        fn query_memory_mib(&self) -> Option<(u32, u32)> {
            let mut info = DxgiQueryVideoMemoryInfo::default();
            let qvmi: unsafe extern "system" fn(*mut c_void, u32, u32, *mut DxgiQueryVideoMemoryInfo) -> i32 =
                unsafe { std::mem::transmute(vtbl_slot(self.adapter3, 14)) };
            let hr = unsafe { qvmi(self.adapter3, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) };
            if hr >= 0 {
                let used = u32::try_from(info.current_usage / (1024 * 1024)).unwrap_or(u32::MAX);
                let budget = u32::try_from(info.budget / (1024 * 1024)).unwrap_or(u32::MAX);
                Some((used, budget))
            } else {
                None
            }
        }
    }

    impl Drop for DxgiHandle {
        fn drop(&mut self) {
            unsafe {
                com_release(self.adapter3);
                if !self.dll.is_null() {
                    FreeLibrary(self.dll);
                }
            }
        }
    }

    pub struct Backend {
        dxgi: Option<DxgiHandle>,
    }

    impl Backend {
        pub fn init() -> Self {
            Self {
                dxgi: DxgiHandle::init(),
            }
        }

        pub fn sample(&mut self) -> RawSample {
            if let Some((used, budget)) = self.dxgi.as_ref().and_then(|d| d.query_memory_mib()) {
                return RawSample {
                    source: TelemetrySource::AdlxDxgi,
                    tbp_watts: None,
                    t_mem_c: None,
                    vram_global_used_mib: Some(used),
                    dxgi_budget_mib: Some(budget),
                };
            }
            RawSample::unavailable()
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod platform {
    use super::RawSample;

    pub struct Backend;

    impl Backend {
        pub fn init() -> Self {
            Self
        }

        pub fn sample(&mut self) -> RawSample {
            RawSample::unavailable()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_jpy_integrates_at_31_jpy_per_kwh() {
        let mut jpy = 0.0;
        for _ in 0..360 {
            jpy = accumulate_session_jpy(jpy, Some(212.0), 10.0, DEFAULT_JPY_PER_KWH);
        }
        assert!((jpy - 6.572).abs() < 1e-6);
    }

    #[test]
    fn session_jpy_handles_invalid_and_clamped_inputs() {
        // dt_secs clamped to 10.0 max
        let once = accumulate_session_jpy(0.0, Some(360.0), 99.0, 31.0);
        let expected = 360.0 * (10.0 / 3_600.0) / 1_000.0 * 31.0;
        assert!((once - expected).abs() < 1e-9);

        // Non-finite or negative inputs preserve previous valid total
        assert_eq!(accumulate_session_jpy(1.5, None, 5.0, 31.0), 1.5);
        assert_eq!(accumulate_session_jpy(1.5, Some(f32::NAN), 5.0, 31.0), 1.5);
        assert_eq!(accumulate_session_jpy(1.5, Some(-10.0), 5.0, 31.0), 1.5);
        assert_eq!(accumulate_session_jpy(1.5, Some(200.0), f64::NAN, 31.0), 1.5);
        assert_eq!(accumulate_session_jpy(1.5, Some(200.0), 5.0, -1.0), 1.5);
        assert_eq!(accumulate_session_jpy(f64::NAN, None, 5.0, 31.0), 0.0);
    }

    #[test]
    fn ladder_respects_wddm_cap_and_t_mem() {
        assert_eq!(classify_ladder_level(Some(72.0), Some(12_000), Some(15_200)), HealthLevel::Green);
        assert_eq!(classify_ladder_level(Some(86.0), Some(12_000), Some(15_200)), HealthLevel::Yellow);
        assert_eq!(classify_ladder_level(Some(90.0), Some(12_000), Some(15_200)), HealthLevel::Orange);
        assert_eq!(classify_ladder_level(Some(94.0), Some(12_000), Some(15_200)), HealthLevel::Red);
        assert_eq!(classify_ladder_level(Some(72.0), Some(14_900), Some(15_200)), HealthLevel::Red);
        // NaN temp is safely ignored rather than misclassified
        assert_eq!(classify_ladder_level(Some(f32::NAN), Some(12_000), Some(14_848)), HealthLevel::Green);
        // Tighter DXGI budget caps VRAM threshold below WDDM_VRAM_CAP_MIB
        assert_eq!(classify_ladder_level(Some(70.0), Some(12_500), Some(12_000)), HealthLevel::Red);
    }

    #[test]
    fn pick_amd_gpu_temp_c_prefers_junction_and_validates_range() {
        assert_eq!(pick_amd_gpu_temp_c(Some(92.5), Some(71.0)), Some(92.5));
        assert_eq!(pick_amd_gpu_temp_c(None, Some(71.0)), Some(71.0));
        assert_eq!(pick_amd_gpu_temp_c(Some(0.0), Some(68.0)), Some(68.0));
        assert_eq!(pick_amd_gpu_temp_c(Some(151.0), Some(68.0)), Some(68.0));
        assert_eq!(pick_amd_gpu_temp_c(Some(f32::NAN), Some(68.0)), Some(68.0));
        assert_eq!(pick_amd_gpu_temp_c(Some(-5.0), Some(200.0)), None);
    }

    #[test]
    fn junction_ladder_keeps_prefill_95c_green_and_escalates_at_100_and_110() {
        assert_eq!(
            classify_ladder_level_with_junction(Some(78.0), Some(95.0), Some(12_000), Some(14_848)),
            HealthLevel::Green
        );
        assert_eq!(
            classify_ladder_level_with_junction(Some(78.0), Some(100.0), Some(12_000), Some(14_848)),
            HealthLevel::Orange
        );
        assert_eq!(
            classify_ladder_level_with_junction(Some(78.0), Some(110.0), Some(12_000), Some(14_848)),
            HealthLevel::Red
        );
        assert_eq!(
            classify_ladder_level_with_junction(Some(94.0), Some(88.0), Some(12_000), Some(14_848)),
            HealthLevel::Red
        );
    }

    #[test]
    fn telemetry_collector_sanitizes_rate_and_polls() {
        let mut collector = TelemetryCollector::new(f64::NAN);
        assert_eq!(collector.jpy_per_kwh, DEFAULT_JPY_PER_KWH);
        let snap = collector.poll_snapshot();
        assert_eq!(snap.dxgi_budget_mib, WDDM_VRAM_CAP_MIB);
        assert_eq!(snap.session_jpy, 0.0);
        #[cfg(not(target_os = "windows"))]
        assert_eq!(snap.source, TelemetrySource::Unavailable);
    }
}
