//! Windows kill-on-close Job Object containment for Strata Desktop.
//!
//! Its only handle is this process's, which the OS closes however the process ends;
//! closing the last handle ends every child process in the job.

/// The kill-on-close Job Object that holds everything this app starts (Windows). Its only handle is this process's,
/// which the system closes however the process ends; closing the last handle ends every process in the job.
#[cfg(windows)]
pub(crate) mod job {
    use std::ffi::c_void;

    type Handle = *mut c_void;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;
    /// A process may ask to start a child outside the job (CREATE_BREAKAWAY_FROM_JOB). Only the app updater does, for the
    /// installer that replaces this app: it must outlive the app, which the kill-on-close job would otherwise prevent.
    const JOB_OBJECT_LIMIT_BREAKAWAY_OK: u32 = 0x0800;
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;

    #[repr(C)]
    #[derive(Default)]
    struct BasicLimits {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        counts: [u64; 6],
    }

    #[repr(C)]
    #[derive(Default)]
    struct ExtendedLimits {
        basic: BasicLimits,
        io: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(attributes: *mut c_void, name: *const u16) -> Handle;
        fn SetInformationJobObject(job: Handle, class: i32, info: *mut c_void, len: u32) -> i32;
        fn AssignProcessToJobObject(job: Handle, process: Handle) -> i32;
        fn GetCurrentProcess() -> Handle;
        fn CloseHandle(handle: Handle) -> i32;
        fn IsProcessInJob(process: Handle, job: Handle, result: *mut i32) -> i32;
    }

    /// Is this process inside any job object? (The self-test asks, so an installed build proves it is contained.)
    pub fn current_process_in_a_job() -> bool {
        let mut result = 0i32;
        unsafe { IsProcessInJob(GetCurrentProcess(), std::ptr::null_mut(), &mut result) != 0 && result != 0 }
    }

    pub struct Job(Handle);

    // The handle is a plain kernel object handle, usable from any thread.
    unsafe impl Send for Job {}
    unsafe impl Sync for Job {}

    impl Job {
        /// A new job that ends all of its processes when its last handle closes. None if the system refuses.
        pub fn kill_on_close() -> Option<Job> {
            unsafe {
                let handle = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
                if handle.is_null() {
                    return None;
                }
                let mut info = ExtendedLimits::default();
                info.basic.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK;
                let ok = SetInformationJobObject(
                    handle,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                    &mut info as *mut ExtendedLimits as *mut c_void,
                    std::mem::size_of::<ExtendedLimits>() as u32,
                );
                if ok == 0 {
                    CloseHandle(handle);
                    return None;
                }
                Some(Job(handle))
            }
        }

        /// Put a process (by handle) in the job; everything it starts later joins too.
        pub fn assign_raw(&self, process: *mut c_void) -> bool {
            if process.is_null() {
                return false;
            }
            unsafe { AssignProcessToJobObject(self.0, process) != 0 }
        }

        /// Put this very process in the job, so the host and everything below it are contained.
        pub fn assign_current(&self) -> bool {
            self.assign_raw(unsafe { GetCurrentProcess() })
        }
    }

    impl Drop for Job {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CloseHandle(self.0);
                }
            }
        }
    }
}

/// Held for the life of the process. The handle is deliberately never closed by us: the system closes it when the
/// process ends, by any route, and that is the moment the job ends what is left in it.
#[cfg(windows)]
static APP_JOB: std::sync::OnceLock<job::Job> = std::sync::OnceLock::new();

/// Is the app inside a job object right now? Always false off Windows.
pub(crate) fn app_is_contained() -> bool {
    #[cfg(windows)]
    {
        job::current_process_in_a_job()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Put this process (and so everything it starts) in a kill-on-close job. True if it is contained now.
pub(crate) fn contain_app() -> bool {
    #[cfg(windows)]
    {
        if APP_JOB.get().is_some() {
            return true;
        }
        if let Some(job) = job::Job::kill_on_close() {
            if job.assign_current() {
                // Never drop an assigned KILL_ON_JOB_CLOSE handle if another thread raced into APP_JOB.set;
                // closing it would immediately terminate this process.
                if let Err(raced) = APP_JOB.set(job) {
                    std::mem::forget(raced);
                }
                return true;
            }
        }
        eprintln!("[strata] could not put the app in a job object; engines are stopped by the host and their owners instead");
        false
    }
    #[cfg(not(windows))]
    {
        false
    }
}
