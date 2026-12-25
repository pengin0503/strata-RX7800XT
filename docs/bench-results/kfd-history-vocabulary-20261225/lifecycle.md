# KFD lifecycle check

On 2026-12-25 at 19:23:34 JST one gfxhub page fault appeared in the kernel log for a runner. The third short Needle case in a repeated suite exited during token embedding upload. A fresh process completed all 14 cases. This is a stability caveat. The startup check below does not establish the cause.

## Reproduced separately

With the driver at `50a05dcbc` a probe that creates no queues still emitted a warning. The final unmap completed and the final free returned EPERM. Only the driver allocated and registered a signal page. No queue waited for a signal event.

| Probe observation | 50a05dcbc | d9e16ef5a |
|---|---:|---:|
| AMDKFD_IOC_CREATE_EVENT | 1 | 0 |
| Failed AMDKFD_IOC_FREE_MEMORY_OF_GPU | 1 | 0 |

After removal, the first SDMA-only check reported 0 mismatches. The first combined check reported 200 PM4 iterations with a 10.219 µs median and 0 copy mismatches. During the separate repeated run starting 19:28:35 JST, all 128 SDMA-only checks and 16 combined checks passed, with no new page fault, GPU reset or signal-buffer warning in the sampled kernel log. Swap counters remained zero.

## Replay from each revision in its own extracted source directory

Use the named RX 7800 XT in isolation. The initial strace checks the calling process only.

```bash
set -e
b=$(mktemp -d)
cmake -S engine/src/kfd_native -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C "$b" bench_kfd_4chain_gfx1101
probe="$b/bench_kfd_4chain_gfx1101"
strace -qq -e trace=ioctl -o "$b/probe.trace" "$probe" --probe-only
grep -E 'CREATE_EVENT|FREE_MEMORY_OF_GPU' "$b/probe.trace"
start=$(date --iso-8601=seconds)
for i in $(seq 1 128); do "$probe" --sdma-only >> "$b/sdma.log"; done
for i in $(seq 1 16); do "$probe" >> "$b/pm4.log"; done
grep -c 'PASS.*SDMA' "$b/sdma.log"
grep -c 'PASS.*ComputeRing' "$b/pm4.log"
journalctl -k --since "$start" --grep='page fault|GPU reset|Free signal BO' --no-pager
```
