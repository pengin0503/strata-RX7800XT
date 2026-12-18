"""Source contract for the real resume entry point (GPU fault injection is separate)."""
import unittest
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1] / "engine"


class Dflash2ResumeContract(unittest.TestCase):
    def test_wait_failure_precedes_lineage_mutation_and_reaches_server(self):
        ring = (ENGINE / "src/core/dflash2_ring.inl").read_text()
        body = ring.split("bool Dflash2Drafter::begin_request(", 1)[1].split(
            "void Dflash2Drafter::note_rows(", 1)[0]
        self.assertLess(body.index("if (!context_wait(err)) return false;"),
                        body.index("++ring_stats.requests;"))
        serve = (ENGINE / "src/program/generate.cpp").read_text()
        self.assertRegex(serve, r"if \(!df2\.begin_request\([^;]*&cold, err\)\) return false;")

    def test_failed_sync_is_sticky_and_does_not_publish_log(self):
        runtime = (ENGINE / "src/core/dflash2_runtime.inl").read_text()
        body = runtime.split("bool Dflash2Drafter::context_wait(", 1)[1].split(
            "bool Dflash2Drafter::draft(", 1)[0]
        self.assertLess(body.index("if (!ctx_wait_error_.empty())"), body.index("if (!ctx_pending_)"))
        self.assertLess(body.index("ctx_wait_error_ ="), body.index("ctx_pending_ = false;"))
        self.assertLess(body.index("ctx_pending_ = false;"), body.index("log_flush();"))
