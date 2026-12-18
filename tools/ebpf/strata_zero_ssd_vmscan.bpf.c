// SPDX-License-Identifier: GPL-2.0
/*
 * Strata Zero-SSD Swap / Direct-Reclaim eBPF Guard (Phase 9, Item 5)
 *
 * Monitors Linux vmscan tracepoints in real time to protect RX 7800 XT + Zen 5
 * local LLM servers (both strata-nemochonk and Qwen4) from silent host-RAM
 * exhaustion, direct-reclaim stalls, and SSD swapout writes.
 *
 * Build on Ubuntu 24.04.5 LTS (Linux 6.8+):
 *   clang -O2 -g -target bpf -D__TARGET_ARCH_x86 \
 *     -I/usr/include/x86_64-linux-gnu \
 *     -c tools/ebpf/strata_zero_ssd_vmscan.bpf.c \
 *     -o strata_zero_ssd_vmscan.bpf.o
 */

#include <linux/bpf.h>
#include <linux/types.h>
#include <bpf/bpf_helpers.h>

#define STRATA_TASK_COMM_LEN 16
#define STRATA_MAX_TRACKED_PIDS 4096

/* Global system-wide counter indices for strata_vmscan_global_stats. */
enum strata_vmscan_global_stat_idx {
    STRATA_STAT_DIRECT_RECLAIM_BEGIN = 0,
    STRATA_STAT_WRITEPAGE = 1,
    STRATA_STAT_KSWAPD_WAKE = 2,
    STRATA_STAT_LAST_VIOLATION_PID = 3,
    STRATA_STAT_LAST_VIOLATION_NS = 4,
    STRATA_STAT_DROPPED_PID_UPDATES = 5,
    STRATA_STAT_MAX = 6,
};

/* Per-PID vmscan telemetry record. */
struct strata_pid_vmscan_stats {
    __u64 direct_reclaim_count;
    __u64 writepage_count;
    __u64 kswapd_wake_count;
    __u64 last_event_ns;
    char comm[STRATA_TASK_COMM_LEN];
};

/*
 * Tracepoint context layouts matching Linux 6.8+ /sys/kernel/tracing/events/vmscan/
 * format definitions (common header is 8 bytes).
 */
struct strata_tp_mm_vmscan_direct_reclaim_begin {
    __u64 __common_header;
    __s32 order;
    __u32 gfp_flags;
};

struct strata_tp_mm_vmscan_writepage {
    __u64 __common_header;
    __u64 pfn;
    __s32 reclaim_flags;
};

struct strata_tp_mm_vmscan_kswapd_wake {
    __u64 __common_header;
    __s32 nid;
    __s32 zid;
    __s32 order;
};

/* System-wide monotonic counters (BPF_MAP_TYPE_ARRAY). */
struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, STRATA_STAT_MAX);
    __type(key, __u32);
    __type(value, __u64);
} strata_vmscan_global_stats SEC(".maps");

/* Per-PID vmscan counters (BPF_MAP_TYPE_LRU_HASH to prevent permanent map exhaustion). */
struct {
    __uint(type, BPF_MAP_TYPE_LRU_HASH);
    __uint(max_entries, STRATA_MAX_TRACKED_PIDS);
    __type(key, __u32);
    __type(value, struct strata_pid_vmscan_stats);
} strata_vmscan_pid_stats SEC(".maps");

static __always_inline void strata_bump_global(__u32 idx) {
    __u64 *val = bpf_map_lookup_elem(&strata_vmscan_global_stats, &idx);
    if (val) {
        __sync_fetch_and_add(val, 1);
    }
}

static __always_inline void strata_set_global(__u32 idx, __u64 new_val) {
    __u64 *val = bpf_map_lookup_elem(&strata_vmscan_global_stats, &idx);
    if (val) {
        __atomic_store_n(val, new_val, __ATOMIC_RELAXED);
    }
}

static __always_inline struct strata_pid_vmscan_stats *
strata_get_or_init_pid_stats(__u32 pid, __u64 now_ns) {
    struct strata_pid_vmscan_stats *entry =
        bpf_map_lookup_elem(&strata_vmscan_pid_stats, &pid);
    if (entry) {
        __atomic_store_n(&entry->last_event_ns, now_ns, __ATOMIC_RELAXED);
        return entry;
    }

    struct strata_pid_vmscan_stats init = {};
    init.last_event_ns = now_ns;
    bpf_get_current_comm(&init.comm, sizeof(init.comm));
    long rc = bpf_map_update_elem(&strata_vmscan_pid_stats, &pid, &init, BPF_ANY);
    if (rc < 0) {
        strata_bump_global(STRATA_STAT_DROPPED_PID_UPDATES);
        return 0;
    }
    return bpf_map_lookup_elem(&strata_vmscan_pid_stats, &pid);
}

SEC("tracepoint/vmscan/mm_vmscan_direct_reclaim_begin")
int handle_mm_vmscan_direct_reclaim_begin(
    struct strata_tp_mm_vmscan_direct_reclaim_begin *ctx) {
    (void)ctx;
    __u32 pid = (__u32)(bpf_get_current_pid_tgid() >> 32);
    __u64 now_ns = bpf_ktime_get_ns();

    strata_bump_global(STRATA_STAT_DIRECT_RECLAIM_BEGIN);

    struct strata_pid_vmscan_stats *stats =
        strata_get_or_init_pid_stats(pid, now_ns);
    if (stats) {
        __sync_fetch_and_add(&stats->direct_reclaim_count, 1);
    }
    return 0;
}

SEC("tracepoint/vmscan/mm_vmscan_writepage")
int handle_mm_vmscan_writepage(struct strata_tp_mm_vmscan_writepage *ctx) {
    (void)ctx;
    __u32 pid = (__u32)(bpf_get_current_pid_tgid() >> 32);
    __u64 now_ns = bpf_ktime_get_ns();

    strata_bump_global(STRATA_STAT_WRITEPAGE);
    strata_set_global(STRATA_STAT_LAST_VIOLATION_PID, (__u64)pid);
    strata_set_global(STRATA_STAT_LAST_VIOLATION_NS, now_ns);

    struct strata_pid_vmscan_stats *stats =
        strata_get_or_init_pid_stats(pid, now_ns);
    if (stats) {
        __sync_fetch_and_add(&stats->writepage_count, 1);
    }
    return 0;
}

SEC("tracepoint/vmscan/mm_vmscan_kswapd_wake")
int handle_mm_vmscan_kswapd_wake(struct strata_tp_mm_vmscan_kswapd_wake *ctx) {
    (void)ctx;
    __u32 pid = (__u32)(bpf_get_current_pid_tgid() >> 32);
    __u64 now_ns = bpf_ktime_get_ns();

    strata_bump_global(STRATA_STAT_KSWAPD_WAKE);

    struct strata_pid_vmscan_stats *stats =
        strata_get_or_init_pid_stats(pid, now_ns);
    if (stats) {
        __sync_fetch_and_add(&stats->kswapd_wake_count, 1);
    }
    return 0;
}

char LICENSE[] SEC("license") = "GPL";
