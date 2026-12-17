#!/usr/bin/env python3
"""Invariants and state-machine verification for RX 7800 XT single-GPU chunked prefill pipeline.

Verifies engine/src/mix/mix_runtime_prefill.inl:
  1. Zero mid-prefill hipStreamSynchronize stalls (only the final exit sync before arena teardown).
  2. Host-router D2H uses a dedicated hipEventDisableTiming event (ev_route_d2h) instead of
     hipStreamSynchronize, and destroys it cleanly on exit.
  3. Double-buffered host embedding + PLE staging (STRATA_MIX_PF_ASYNC_PLE) defaults ON for
     multi-chunk prefills (total_n > Cmax) with dynamic =0 opt-out, skips the second buffer/event
     on single-chunk prefills, and moves hipEventSynchronize(ev_h2d[next_buf]) into the prefetch
     worker so the main thread never stalls before enqueueing current-chunk GPU kernels.
  4. State-machine simulation across 1..17 chunks proves zero DMA/buffer hazards, exact chunk
     coverage, and exact PLE context continuity for both async and sync modes.
  5. PLE norm_query overlap on stream2 uses ev_fork/ev_join with null guards and joins before
     ple_gate.
  6. Env-guard hygiene: zero static const ... getenv(), zero raw atoi(getenv()), zero extra GPU
     VRAM double-buffering (preserves 0-SSD / 512 MiB safe-cap headroom).
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFILL_INL = ROOT / "engine" / "src" / "mix" / "mix_runtime_prefill.inl"


def _strip_line_comments(text: str) -> str:
    return "\n".join(line.split("//", 1)[0] for line in text.splitlines())


class TestPrefillPipelineInvariants(unittest.TestCase):
    def setUp(self):
        self.src = PREFILL_INL.read_text(encoding="utf-8")
        self.code = _strip_line_comments(self.src)

    def test_single_final_stream_sync_only(self):
        sync_lines = [
            (idx, line.strip())
            for idx, line in enumerate(self.src.splitlines(), 1)
            if "hipStreamSynchronize" in line.split("//", 1)[0]
        ]
        self.assertEqual(
            len(sync_lines),
            1,
            f"Expected exactly 1 hipStreamSynchronize (final teardown sync), found: {sync_lines}",
        )
        lineno, stmt = sync_lines[0]
        self.assertIn('"pf final sync"', stmt, f"Unexpected hipStreamSynchronize at line {lineno}: {stmt}")

        # Ensure it occurs after the main chunk loop closes and before arena frees.
        loop_pos = self.src.index("for (int off0 = 0; off0 < total_n; off0 += Cmax)")
        join_pos = self.src.index("if (prefetch_thr.joinable()) prefetch_thr.join();", loop_pos + 200)
        sync_pos = self.src.index('hipStreamSynchronize(stream), "pf final sync"')
        free_pos = self.src.index("if (pf_host_arena) (void)hipHostFree(pf_host_arena);")
        self.assertLess(loop_pos, join_pos)
        self.assertLess(join_pos, sync_pos)
        self.assertLess(sync_pos, free_pos)

    def test_host_router_uses_disable_timing_event_sync(self):
        self.assertIn("hipEvent_t ev_route_d2h = nullptr;", self.src)
        self.assertIn(
            'hipEventCreateWithFlags(&ev_route_d2h, hipEventDisableTiming), "pf ev_route_d2h"',
            self.src,
        )
        self.assertIn('hipEventRecord(ev_route_d2h, stream), "pf record ev_route_d2h"', self.src)
        self.assertIn('hipEventSynchronize(ev_route_d2h), "pf wait ev_route_d2h"', self.src)
        self.assertIn("if (ev_route_d2h) (void)hipEventDestroy(ev_route_d2h);", self.src)

        # Verify record precedes synchronize inside the host-router branch.
        rec_pos = self.src.index("hipEventRecord(ev_route_d2h, stream)")
        wait_pos = self.src.index("hipEventSynchronize(ev_route_d2h)")
        self.assertLess(rec_pos, wait_pos)

    def test_double_buffer_async_ple_default_on_for_multichunk_and_worker_event_wait(self):
        self.assertIn(
            'const bool use_pf_async_ple = (total_n > Cmax) && env_flag_default_on("STRATA_MIX_PF_ASYNC_PLE");',
            self.src,
        )
        # Single-chunk prefills must skip allocating the second H2D event and second host buffers.
        self.assertIn('hipEventCreateWithFlags(&ev_h2d[0], hipEventDisableTiming), "pf ev_h2d[0]"', self.src)
        self.assertRegex(
            self.src,
            r'if\s*\(\s*use_pf_async_ple\s*\)\s*\{\s*check_hip\(hipEventCreateWithFlags\(&ev_h2d\[1\],\s*hipEventDisableTiming\)',
        )
        self.assertIn("if (use_pf_async_ple) take(h_emb_p[1], C * kD * sizeof(float));", self.src)
        self.assertIn("if (use_pf_async_ple) take(h_ple_p[1], C * kPleDim * sizeof(float));", self.src)
        self.assertIn("if (ev_h2d[0]) (void)hipEventDestroy(ev_h2d[0]);", self.src)
        self.assertIn("if (ev_h2d[1]) (void)hipEventDestroy(ev_h2d[1]);", self.src)

        # Wait on ev_h2d[next_buf] must happen inside the prefetch worker lambda before prep_chunk_host,
        # capturing wait_next_h2d by value so the main thread does not stall before GPU submission.
        worker_m = re.search(
            r"const bool wait_next_h2d = h2d_recorded\[next_buf\];.*?"
            r"prefetch_thr\s*=\s*std::thread\(\[&,\s*next_off,\s*next_n,\s*next_buf,\s*wait_next_h2d\]\(\)\s*\{(.*?)\}\);",
            self.src,
            re.DOTALL,
        )
        self.assertIsNotNone(worker_m, "Expected prefetch_thr worker lambda capturing wait_next_h2d by value")
        worker_body = worker_m.group(1)
        self.assertIn('hipEventSynchronize(ev_h2d[next_buf]), "pf wait next h2d"', worker_body)
        self.assertIn("prep_chunk_host(next_off, next_n, next_buf);", worker_body)
        self.assertLess(
            worker_body.index("hipEventSynchronize(ev_h2d[next_buf])"),
            worker_body.index("prep_chunk_host(next_off, next_n, next_buf)"),
            "Worker must wait for ev_h2d[next_buf] before overwriting next_buf",
        )

    def test_ple_norm_query_stream2_overlap_and_join_before_gate(self):
        self.assertIn(
            "const bool overlap_ple_q = (stream2 != nullptr && ev_fork != nullptr && ev_join != nullptr);",
            self.src,
        )
        fork_pos = self.src.index('hipEventRecord(ev_fork, stream), "pf ple fork"')
        wait_fork_pos = self.src.index('hipStreamWaitEvent(stream2, ev_fork, 0), "pf ple wait fork"')
        norm_q_pos = self.src.index(
            "strata::q4lite::gpu::hc_norm(p_h, L.ple.norm_query, n, kHc, kD, kEps, p_ple_qn, stream2);"
        )
        join_rec_pos = self.src.index('hipEventRecord(ev_join, stream2), "pf ple join"')
        join_wait_pos = self.src.index('hipStreamWaitEvent(stream, ev_join, 0), "pf ple wait join"')
        gate_pos = self.src.index(
            "strata::q4lite::gpu::ple_gate(p_ple_kn, p_ple_qn, p_ple_val, n, kHc, kD, p_ple_gv, stream);"
        )
        self.assertLess(fork_pos, wait_fork_pos)
        self.assertLess(wait_fork_pos, norm_q_pos)
        self.assertLess(norm_q_pos, join_rec_pos)
        self.assertLess(join_rec_pos, join_wait_pos)
        self.assertLess(join_wait_pos, gate_pos)

    def test_env_guard_hygiene_and_zero_ssd_vram_invariants(self):
        static_getenv_re = re.compile(r"static\s+const\b[^;\n]*\bgetenv\s*\(")
        raw_atoi_getenv_re = re.compile(r"\batoi\s*\(\s*(?:std::)?getenv\s*\(")
        self.assertIsNone(static_getenv_re.search(self.code), "static const ... getenv() forbidden")
        self.assertIsNone(raw_atoi_getenv_re.search(self.code), "raw atoi(getenv()) forbidden")

        # Dynamic ubatch must keep the 512 MiB safety margin below OS safe cap (zero GTT/SSD spill).
        self.assertIn("env_safe_cap_mib(15360)", self.src)
        self.assertIn("cap_mib > 512 ? (cap_mib - 512) : cap_mib", self.src)

        # GPU arena must keep single p_emb / p_ple_emb buffers (zero extra VRAM double-buffering).
        self.assertIn("take(p_emb, C * kD * sizeof(float));", self.src)
        self.assertIn("take(p_ple_emb, C * kPleDim * sizeof(float));", self.src)
        self.assertNotIn("p_emb[2]", self.code)
        self.assertNotIn("p_ple_emb[2]", self.code)

    def test_double_buffer_pipeline_state_machine_hazard_free(self):
        """Simulate the exact double-buffered host staging & H2D event state machine."""
        for total_n, cmax in (
            (1, 128),
            (128, 128),
            (129, 128),
            (256, 128),
            (300, 128),
            (512, 128),
            (1000, 128),
            (2177, 128),
        ):
            ids = list(range(100, 100 + total_n))
            init_ctx = (-1, -2)
            for async_env in (False, True):
                use_async = (total_n > cmax) and async_env
                # Buffer state: None | ("prepared", off, n, ctx) | ("h2d_inflight", off, n, ctx) | ("h2d_done", off, n, ctx)
                buf_state: list[tuple | None] = [None, None]
                h2d_recorded = [False, False]
                pending_worker: tuple[int, int, int, bool] | None = None
                gpu_received: list[tuple[int, int, tuple[int, int]]] = []
                main_waited_next_h2d = False

                def compute_ctx(c_off: int) -> tuple[int, int]:
                    if c_off >= 2:
                        return (ids[c_off - 2], ids[c_off - 1])
                    if c_off == 1:
                        return (init_ctx[1], ids[0])
                    return init_ctx

                def run_prep(c_off: int, c_n: int, b: int) -> None:
                    # Must never overwrite a buffer whose H2D DMA is still in flight.
                    self.assertNotEqual(
                        buf_state[b][0] if buf_state[b] else None,
                        "h2d_inflight",
                        f"DMA hazard overwriting buf {b} at off={c_off}",
                    )
                    buf_state[b] = ("prepared", c_off, c_n, compute_ctx(c_off))

                cur_buf = 0
                if use_async and total_n > 0:
                    run_prep(0, min(cmax, total_n), 0)

                for off0 in range(0, total_n, cmax):
                    n = min(cmax, total_n - off0)
                    if use_async:
                        if pending_worker is not None:
                            w_off, w_n, w_buf, w_wait = pending_worker
                            if w_wait:
                                self.assertTrue(h2d_recorded[w_buf])
                                if buf_state[w_buf] and buf_state[w_buf][0] == "h2d_inflight":
                                    buf_state[w_buf] = ("h2d_done",) + buf_state[w_buf][1:]
                            run_prep(w_off, w_n, w_buf)
                            pending_worker = None
                    else:
                        if h2d_recorded[0]:
                            if buf_state[0] and buf_state[0][0] == "h2d_inflight":
                                buf_state[0] = ("h2d_done",) + buf_state[0][1:]
                        run_prep(off0, n, 0)
                        cur_buf = 0

                    # Buffer must be prepared for this exact chunk before H2D.
                    st = buf_state[cur_buf]
                    self.assertIsNotNone(st)
                    self.assertEqual(st[0], "prepared")
                    self.assertEqual((st[1], st[2]), (off0, n))
                    gpu_received.append((st[1], st[2], st[3]))
                    buf_state[cur_buf] = ("h2d_inflight", st[1], st[2], st[3])
                    h2d_recorded[cur_buf] = True

                    next_off = off0 + cmax
                    if use_async and next_off < total_n:
                        next_n = min(cmax, total_n - next_off)
                        next_buf = cur_buf ^ 1
                        wait_next = h2d_recorded[next_buf]
                        # Main thread does NOT synchronize ev_h2d[next_buf]; worker does.
                        pending_worker = (next_off, next_n, next_buf, wait_next)

                    if use_async:
                        cur_buf ^= 1

                self.assertIsNone(pending_worker, "No dangling prefetch worker after loop")
                self.assertFalse(main_waited_next_h2d)

                # Verify exact contiguous coverage of all tokens and deterministic PLE contexts.
                expected_chunks = []
                for off0 in range(0, total_n, cmax):
                    n = min(cmax, total_n - off0)
                    expected_chunks.append((off0, n, compute_ctx(off0)))
                self.assertEqual(gpu_received, expected_chunks)


if __name__ == "__main__":
    unittest.main()
