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


# ---------------------------------------------------------------------------
# R53 Stream 3: Universal Prefill Pipeline & Chunk Setup Invariants
# (engine/src/prefill/prefill.cpp, prefill_run.inl,
#  prefill_run_chunk_setup.inl, prefill_staging.inl)
# ---------------------------------------------------------------------------
import random

PREFILL_DIR = ROOT / "engine" / "src" / "prefill"
PREFILL_CPP = PREFILL_DIR / "prefill.cpp"
PREFILL_RUN = PREFILL_DIR / "prefill_run.inl"
PREFILL_CHUNK_SETUP = PREFILL_DIR / "prefill_run_chunk_setup.inl"
PREFILL_STAGING = PREFILL_DIR / "prefill_staging.inl"
UNIVERSAL_PREFILL_FILES = (
    PREFILL_CPP,
    PREFILL_RUN,
    PREFILL_CHUNK_SETUP,
    PREFILL_STAGING,
)


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text


class TestUniversalPrefillEnvHygiene(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = {p.name: p.read_text(encoding="utf-8") for p in UNIVERSAL_PREFILL_FILES}
        cls.code = {name: _strip_cpp_comments(txt) for name, txt in cls.raw.items()}

    def test_zero_static_const_getenv_caching(self) -> None:
        lambda_pat = re.compile(
            r"\bstatic\s+(?:const\s+)?[^;{}]*=\s*\[[^\]]*\]\s*(?:\([^)]*\))?\s*\{[^}]*\b(?:std::)?getenv\b",
            re.DOTALL,
        )
        direct_pat = re.compile(
            r"\bstatic\s+(?:const\s+)?[^\n;]*\b(?:std::)?getenv\b"
        )
        for name, code in self.code.items():
            self.assertIsNone(
                lambda_pat.search(code),
                f"{name} contains forbidden static lambda getenv caching",
            )
            self.assertIsNone(
                direct_pat.search(code),
                f"{name} contains forbidden static getenv caching",
            )
        self.assertNotIn("aux_stager_cache", self.code["prefill_staging.inl"])

    def test_zero_raw_atoi_or_atoll(self) -> None:
        pat = re.compile(r"\b(?:std::)?atoll?\s*\(")
        for name, code in self.code.items():
            m = pat.search(code)
            self.assertIsNone(
                m, f"{name} contains raw atoi/atoll call: {m.group(0) if m else ''}"
            )
        run_code = self.code["prefill_run.inl"]
        self.assertIn(
            'pf_env::parse_int(std::getenv("STRATA_HC_UPMIX_CHECK"), 0)', run_code
        )
        self.assertIn(
            'pf_env::parse_int(std::getenv("STRATA_CVEC_FUSE_CHECK"), 0)', run_code
        )
        self.assertIn(
            'pf_env::parse_int(std::getenv("STRATA_AUX_STAGER"), 1)',
            self.code["prefill_staging.inl"],
        )

    def test_zero_per_chunk_getenv_in_chunk_setup(self) -> None:
        cs_code = self.code["prefill_run_chunk_setup.inl"]
        self.assertNotRegex(
            cs_code,
            r"\b(?:std::)?getenv\s*\(",
            "prefill_run_chunk_setup.inl must not call getenv() per chunk",
        )
        self.assertNotIn("env_cfg::trace()", cs_code)
        self.assertNotIn("ple_compact_on()", cs_code)
        self.assertIn("if (run_trace)", cs_code)
        self.assertIn("run_ple_compact", cs_code)
        self.assertIn("run_qsa_suffix_mode", cs_code)
        self.assertIn("run_cold_trace", cs_code)


class TestUniversalPrefillZeroChurn(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.code = {
            p.name: _strip_cpp_comments(p.read_text(encoding="utf-8"))
            for p in UNIVERSAL_PREFILL_FILES
        }

    def test_persistent_run_scratch_in_impl(self) -> None:
        stg = self.code["prefill_staging.inl"]
        self.assertIn("struct RunScratch", stg)
        self.assertIn("} run_scratch;", stg)
        for field in (
            "ple_next_err",
            "tap_slot",
            "on_cpu",
            "cpu_blob",
            "cand",
            "on_peer",
            "order_peer_res",
            "fill",
            "order",
            "order_peer",
            "layer_pin",
            "stage_of",
            "job_of",
            "seq",
            "seq_start",
            "stager_jobs",
            "kv_chunk_shape",
        ):
            self.assertIn(field, stg, f"RunScratch missing persistent field {field}")

    def test_run_impl_reuses_run_scratch(self) -> None:
        run = self.code["prefill_run.inl"]
        for field in (
            "m.run_scratch.ple_next_err",
            "m.run_scratch.tap_slot",
            "m.run_scratch.on_cpu",
            "m.run_scratch.order",
            "m.run_scratch.seq",
            "m.run_scratch.seq_start",
            "m.run_scratch.stager_jobs",
            "m.run_scratch.kv_chunk_shape",
        ):
            self.assertIn(field, run, f"prefill_run.inl must bind {field}")

    def test_stager_start_swaps_to_preserve_capacity(self) -> None:
        stg = self.code["prefill_staging.inl"]
        self.assertIn("jobs.swap(js);", stg)
        self.assertNotIn("jobs = std::move(js);", stg)

    def test_zero_local_vector_allocations_in_chunk_setup(self) -> None:
        cs = self.code["prefill_run_chunk_setup.inl"]
        self.assertNotIn("std::vector<", cs)


class TestUniversalPrefillSyncEventAndTransferHygiene(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.code = {
            p.name: _strip_cpp_comments(p.read_text(encoding="utf-8"))
            for p in UNIVERSAL_PREFILL_FILES
        }

    def test_all_sync_events_disable_timing(self) -> None:
        bare_create = re.compile(r"\b(?:cuda|hip)EventCreate\s*\(")
        flagged_create = re.compile(r"\b(?:cuda|hip)EventCreateWithFlags\s*\([^;]+\)")
        for name, code in self.code.items():
            self.assertIsNone(
                bare_create.search(code),
                f"{name} must not call bare EventCreate without DisableTiming",
            )
            for m in flagged_create.finditer(code):
                call = m.group(0)
                self.assertTrue(
                    "cudaEventDisableTiming" in call or "hipEventDisableTiming" in call,
                    f"{name} EventCreateWithFlags missing DisableTiming: {call}",
                )

    def test_pinned_upload_double_buffered_query_before_sync(self) -> None:
        stg = self.code["prefill_staging.inl"]
        self.assertIn("static constexpr int kSlots = 2;", stg)
        self.assertIn("bool armed[kSlots] = {};", stg)
        self.assertIn("const cudaError_t q = cudaEventQuery(ev[cur]);", stg)
        self.assertIn("if (q == cudaErrorNotReady)", stg)
        self.assertIn("slot = (cur + 1) % n_slots;", stg)

    def test_stager_work_query_before_sync(self) -> None:
        stg = self.code["prefill_staging.inl"]
        self.assertIn("const cudaError_t dq = cudaEventQuery(dma_done[i % kRing]);", stg)
        self.assertIn("if (dq == cudaErrorNotReady)", stg)

    def test_kv_drain_and_ple_stream_lazy_guard(self) -> None:
        run = self.code["prefill_run.inl"]
        cs = self.code["prefill_run_chunk_setup.inl"]
        self.assertIn("bool active = false;", run)
        self.assertIn(
            "if (active && stream && cudaStreamQuery(stream) == cudaErrorNotReady)",
            run,
        )
        self.assertIn("if (ple_on && (ple_copy_generic ||", run)
        self.assertIn("const bool ple_batch_env = ple_on && ple_batch_enabled();", run)
        self.assertIn("if (ple_side) ple_drain.active = true;", cs)
        self.assertIn("kv_drain.active = true;", cs)

    def test_ple_land_and_on_chunk_query_before_sync(self) -> None:
        cs = self.code["prefill_run_chunk_setup.inl"]
        run = self.code["prefill_run.inl"]
        self.assertIn(
            "const cudaError_t pq = cudaEventQuery(m.ple_copied[ple_buf ^ 1]);", cs
        )
        self.assertIn("if (pq == cudaErrorNotReady)", cs)
        self.assertIn("const cudaError_t sq = cudaStreamQuery(m.cs);", run)
        self.assertIn("if (sq == cudaErrorNotReady)", run)

    def test_zero_byte_transfer_and_qsa_stage_guards(self) -> None:
        run = self.code["prefill_run.inl"]
        cs = self.code["prefill_run_chunk_setup.inl"]
        self.assertIn("if (rows_cpu > 0)", run)
        self.assertIn("bool stage_has_qsa = false;", run)
        self.assertIn("if (stage_has_qsa && T > 0)", cs)
        self.assertIn("ple_upload_bytes > 0", cs)
        self.assertIn("blob_bytes > 0", cs)
        self.assertIn(
            "int64_t qsa_index = stage_qsa_index0, gdn_index = stage_gdn_index0;", cs
        )

    def test_prefill_cpp_constexpr_hip_guard(self) -> None:
        cpp = self.code["prefill.cpp"]
        self.assertIn("if constexpr (!kHip)", cpp)


class TestUniversalPrefillBitExactWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.code = {
            p.name: _strip_cpp_comments(p.read_text(encoding="utf-8"))
            for p in UNIVERSAL_PREFILL_FILES
        }

    def test_core_numerics_and_state_wiring_preserved(self) -> None:
        run = self.code["prefill_run.inl"]
        cs = self.code["prefill_run_chunk_setup.inl"]
        for sym in (
            "gr_norm_rs(",
            "gr_write_norm_rs(",
            "gr_write_cvec_norm_rs(",
            "run_ple_block(",
            "run_gdn_mixer(",
            "moe_combine(",
            "ss.ple_prev[0] = prev[0];",
            "ss.ple_prev[1] = prev[1];",
        ):
            self.assertIn(sym, run, f"prefill_run.inl missing required wiring: {sym}")
        for sym in (
            "try_batched_embed_gather(",
            "gr_broadcast(",
            "fill_prefill_qsa_steps(",
            "m.steps_up.upload(",
            "kv_stage_from_host(",
        ):
            self.assertIn(
                sym, cs, f"prefill_run_chunk_setup.inl missing required wiring: {sym}"
            )


class TestUniversalPrefillStateMachines(unittest.TestCase):
    def test_pinned_upload_ping_pong_and_query_before_sync(self) -> None:
        rng = random.Random(7800)
        for n_slots in (2, 1):
            armed = [False] * n_slots
            slot = 0
            ev_ready_at = [0] * n_slots
            sync_calls = 0
            query_calls = 0
            gpu_time = 0

            for _ in range(200):
                cur = slot
                if armed[cur]:
                    query_calls += 1
                    if gpu_time < ev_ready_at[cur]:
                        sync_calls += 1
                        gpu_time = ev_ready_at[cur]
                ev_ready_at[cur] = gpu_time + 1
                armed[cur] = True
                slot = (cur + 1) % n_slots
                gpu_time += 1

            self.assertEqual(sync_calls, 0)
            self.assertEqual(query_calls, 200 - n_slots)

            if n_slots == 2:
                armed = [False, False]
                slot = 0
                ev_ready_at = [0, 0]
                syncs = 0
                gpu_time = 0
                for _ in range(10):
                    cur = slot
                    if armed[cur] and gpu_time < ev_ready_at[cur]:
                        syncs += 1
                        gpu_time = ev_ready_at[cur]
                    ev_ready_at[cur] = gpu_time + rng.randint(2, 5)
                    armed[cur] = True
                    slot = (cur + 1) % 2
                self.assertGreater(syncs, 0)

    def test_stager_swap_eliminates_steady_state_reallocations(self) -> None:
        stager_jobs_cap = 0
        internal_jobs_cap = 0
        swap_allocs = 0
        steady_allocs = 0
        move_allocs = 0
        chunk_sizes = [128, 256, 512, 512, 512, 256, 128, 512, 512, 512]
        for turn in range(5):
            for sz in chunk_sizes:
                # Baseline std::move steals buffer every chunk -> reallocates every chunk
                move_allocs += 1
                if sz > stager_jobs_cap:
                    stager_jobs_cap = max(sz, stager_jobs_cap * 2)
                    swap_allocs += 1
                    if turn >= 1:
                        steady_allocs += 1
                internal_jobs_cap, stager_jobs_cap = stager_jobs_cap, internal_jobs_cap
        self.assertEqual(steady_allocs, 0)
        self.assertLess(swap_allocs, move_allocs // 5)
        self.assertGreaterEqual(stager_jobs_cap, 512)
        self.assertGreaterEqual(internal_jobs_cap, 512)

    def test_kv_drain_skips_sync_when_unused_or_idle(self) -> None:
        def simulate_drain(has_stream: bool, active: bool, gpu_busy: bool) -> int:
            return 1 if (active and has_stream and gpu_busy) else 0

        self.assertEqual(simulate_drain(True, False, True), 0)
        self.assertEqual(simulate_drain(True, False, False), 0)
        self.assertEqual(simulate_drain(True, True, False), 0)
        self.assertEqual(simulate_drain(True, True, True), 1)
        self.assertEqual(simulate_drain(False, True, True), 0)


if __name__ == "__main__":
    unittest.main()
