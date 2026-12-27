"""Unit and quantitative tests for terminal/serve/thinking_budget_v2.py."""
from __future__ import annotations

import ast
from pathlib import Path
import sys
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVE_DIR = REPO_ROOT / "terminal" / "serve"
sys.path.insert(0, str(SERVE_DIR.parent))

from serve import thinking_budget_v2 as TB2  # noqa: E402


class TestThinkingBudgetV2(unittest.TestCase):
    def test_stdlib_only_no_external_imports(self) -> None:
        """Module must depend strictly on Python stdlib (0 external deps, 0 MiB VRAM)."""
        # Check the shared strict-JSON helper and both package initializers
        # too. Importing the local helper must not hide a third-party dependency.
        controller = SERVE_DIR / "thinking_budget_v2.py"
        control = SERVE_DIR.parent / "strata_control"
        sources = (controller, SERVE_DIR / "__init__.py", control / "json_helpers.py", control / "__init__.py")
        stdlib_names = set(sys.stdlib_module_names)
        imported: set[str] = set()
        for source in sources:
            tree = ast.parse(source.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported.add(alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    self.assertEqual(node.level, 0, f"Unaudited relative import in {source}")
                    if source == controller and node.module == "strata_control.json_helpers":
                        continue
                    imported.add(node.module.split(".")[0])
        non_stdlib = imported - stdlib_names
        self.assertEqual(non_stdlib, set(), f"Non-stdlib imports detected: {non_stdlib}")

    def test_five_regime_classification_and_budgets(self) -> None:
        ctrl = TB2.ThinkingBudgetControllerV2()

        p_ro = ctrl.prepare_turn(
            prompt="next step after reading config",
            is_agent_turn=True,
            last_tool_exit_code=0,
            last_tool_name="read_file",
            enable_trs=False,
        )
        self.assertEqual(p_ro.regime, TB2.ThinkingRegime.AGENT_TOOL_ROUTINE)
        self.assertEqual(p_ro.base_soft_close_tokens, 320)
        self.assertEqual(p_ro.max_tokens, 32768)

        p_dbg = ctrl.prepare_turn(
            prompt="fix AssertionError traceback in pytest",
            is_agent_turn=True,
            last_tool_exit_code=1,
            last_tool_name="pytest",
            enable_trs=False,
        )
        self.assertEqual(p_dbg.regime, TB2.ThinkingRegime.AGENT_DEBUG_HARD)
        self.assertEqual(p_dbg.base_soft_close_tokens, 24576)
        self.assertGreaterEqual(p_dbg.max_tokens, 32768)

        p_ja = ctrl.prepare_turn(
            prompt="日本語でコーヒーの淹れ方の違いを教えてください",
            enable_trs=False,
        )
        self.assertEqual(p_ja.regime, TB2.ThinkingRegime.JA_CHAT)
        self.assertEqual(p_ja.base_soft_close_tokens, 1024)

        p_doc = ctrl.prepare_turn(
            prompt="Please summarize this specification document and list requirements",
            context_tokens=40000,
            enable_trs=False,
        )
        self.assertEqual(p_doc.regime, TB2.ThinkingRegime.LONG_DOC_QA)
        self.assertEqual(p_doc.base_soft_close_tokens, 2048)

        p_code = ctrl.prepare_turn(
            prompt="Implement a Python LRU cache class with O(1) get and put",
            enable_trs=False,
        )
        self.assertEqual(p_code.regime, TB2.ThinkingRegime.CODE_SINGLE)
        self.assertEqual(p_code.base_soft_close_tokens, 8192)

    def test_decs_protects_pre_nrp_exploration_and_catches_post_nrp_loops_en(self) -> None:
        ctrl = TB2.ThinkingBudgetControllerV2()
        ctrl.prepare_turn(
            prompt="Implement binary search in Python",
            regime_override=TB2.ThinkingRegime.CODE_SINGLE,
            enable_trs=False,
        )

        # Pre-NRP exploratory "Wait" and "Hold on" must NOT trigger early exit
        d1 = ctrl.step(
            chunk_text="Wait, if right = len(arr) - 1, then mid = (left + right) // 2.",
            think_tokens_used=180,
            entropy=0.85,
        )
        self.assertFalse(d1.should_close)
        self.assertFalse(d1.nrp_reached)

        d2 = ctrl.step(
            chunk_text="Hold on, let me check the loop invariant when arr is empty.",
            think_tokens_used=260,
            entropy=0.65,
        )
        self.assertFalse(d2.should_close)
        self.assertFalse(d2.nrp_reached)

        # Conclusion anchor completes NRP
        d3 = ctrl.step(
            chunk_text="Therefore, the loop condition is `while left <= right:` and returns -1 if not found.",
            think_tokens_used=340,
            entropy=0.45,
        )
        self.assertFalse(d3.should_close)
        self.assertTrue(d3.nrp_reached)

        # Post-NRP redundant verification markers trigger DECS soft close
        d4 = ctrl.step(
            chunk_text="Wait, let me double check if mid overflows in Python.",
            think_tokens_used=410,
            entropy=0.42,
        )
        self.assertTrue(d4.should_close)
        self.assertEqual(d4.action, TB2.CloseAction.SOFT_CLOSE)
        self.assertEqual(d4.close_sequence, "</think>\n")
        self.assertIn("decs", d4.reason)

    def test_decs_bilingual_ja_redundant_markers(self) -> None:
        ctrl = TB2.ThinkingBudgetControllerV2()
        ctrl.prepare_turn(
            prompt="HTTP/2とHTTP/3の違いを教えて",
            regime_override=TB2.ThinkingRegime.JA_CHAT,
            enable_trs=False,
        )

        # Pre-NRP Japanese exploratory "待って" must be preserved
        d1 = ctrl.step(
            chunk_text="待って、トランスポート層の違いから整理しよう。HTTP/2はTCP、HTTP/3はQUIC(UDP)を使う。",
            think_tokens_used=80,
            entropy=0.72,
        )
        self.assertFalse(d1.should_close)
        self.assertFalse(d1.nrp_reached)

        # Conclusion anchor in Japanese
        d2 = ctrl.step(
            chunk_text="したがって、最大の差はTCPのHead-of-Lineブロッキング解消と0-RTT接続にある。",
            think_tokens_used=150,
            entropy=0.52,
        )
        self.assertFalse(d2.should_close)
        self.assertTrue(d2.nrp_reached)

        # First post-NRP marker (threshold for JA_CHAT is 2, entropy > 0.40)
        d3 = ctrl.step(
            chunk_text="念のため再確認しよう、HTTP/2のストリーム多重化の説明は合っているか。",
            think_tokens_used=220,
            entropy=0.48,
        )
        self.assertFalse(d3.should_close)

        # Second post-NRP marker triggers DECS soft close
        d4 = ctrl.step(
            chunk_text="ちょっと待って、もう一度確認するとTLS 1.3統合の点も正しい。",
            think_tokens_used=290,
            entropy=0.45,
        )
        self.assertTrue(d4.should_close)
        self.assertEqual(d4.reason, "decs_nrp_redundant_loop")
        self.assertGreaterEqual(d4.post_nrp_redundant_markers, 2)

    def test_decs_exploration_cooldown_prevents_premature_exit(self) -> None:
        ctrl = TB2.ThinkingBudgetControllerV2()
        ctrl.prepare_turn(
            prompt="Debug race condition in worker queue",
            regime_override=TB2.ThinkingRegime.AGENT_DEBUG_HARD,
            enable_trs=False,
        )

        # Initial conclusion reached
        ctrl.step(
            chunk_text="The root cause is missing lock acquisition on queue.pop().",
            think_tokens_used=240,
            entropy=0.40,
        )
        # Counterexample / contradiction discovered -> must reset cooldown and NOT exit
        d_contra = ctrl.step(
            chunk_text="Wait, contradiction! Adding that lock causes a deadlock with flush(), still failing.",
            think_tokens_used=320,
            entropy=0.85,
        )
        self.assertFalse(d_contra.should_close)

        d_next = ctrl.step(
            chunk_text="Inspecting lock ordering between queue_lock and flush_lock.",
            think_tokens_used=400,
            entropy=0.70,
        )
        self.assertFalse(d_next.should_close)

    def test_unclosed_tool_call_and_code_fence_guards(self) -> None:
        ctrl = TB2.ThinkingBudgetControllerV2()
        ctrl.prepare_turn(
            prompt="next step",
            is_agent_turn=True,
            last_tool_exit_code=0,
            last_tool_name="read_file",
            enable_trs=False,
        )

        # Even far above soft_close_tokens, unclosed <tool_call> must NEVER close
        d_tc = ctrl.step(
            chunk_text='Therefore ready.\n<tool_call>{"name":"read_file","arguments":{"path":"a.py',
            think_tokens_used=99999,
            entropy=0.05,
        )
        self.assertFalse(d_tc.should_close)
        self.assertEqual(d_tc.reason, "protected_unclosed_structure")

        # Close tool_call -> now soft/hard close is allowed
        d_closed = ctrl.step(
            chunk_text='"}}</tool_call>\nDone.',
            think_tokens_used=350,
            entropy=0.05,
        )
        self.assertTrue(d_closed.should_close)

        # Unclosed markdown code fence protection
        ctrl.prepare_turn(prompt="Implement helper", regime_override=TB2.ThinkingRegime.CODE_SINGLE, enable_trs=False)
        d_code = ctrl.step(
            chunk_text="Therefore the fix is:\n```python\ndef f(x):\n    return x + 1\n",
            think_tokens_used=12000,
            entropy=0.05,
        )
        self.assertFalse(d_code.should_close)
        self.assertEqual(d_code.reason, "protected_unclosed_structure")

        # Backward-compatible should_force_close API
        self.assertFalse(ctrl.should_force_close(99999, inside_tool_call=True))
        self.assertFalse(ctrl.should_force_close(99999, recent_text="<tool_call>{"))
        self.assertTrue(ctrl.should_force_close(9000, recent_text="done"))

    def test_eat_entropy_helpers_and_convergence(self) -> None:
        # Sharp distribution -> near-zero entropy
        h_sharp = TB2.entropy_from_logprobs([-0.001, -10.0, -12.0])
        h_flat = TB2.entropy_from_logprobs([-1.1, -1.1, -1.1])
        self.assertLess(h_sharp, 0.05)
        self.assertGreater(h_flat, 1.0)
        self.assertLess(TB2.entropy_from_confidence(0.99), TB2.entropy_from_confidence(0.5))

        ctrl = TB2.ThinkingBudgetControllerV2()
        ctrl.prepare_turn(
            prompt="Summarize the spec",
            regime_override=TB2.ThinkingRegime.LONG_DOC_QA,
            enable_trs=False,
        )

        # Reach NRP conclusion first, still oscillating entropy -> must not exit yet
        ctrl.step(chunk_text="Section 3 defines the timeout as 30s. Therefore the answer is 30s.", think_tokens_used=130, entropy=0.90)
        d_high = ctrl.step(chunk_text="Checking footnote formatting.", think_tokens_used=160, entropy=0.65)
        self.assertFalse(d_high.should_close)

        # Plateau at low entropy -> EAT converges and exits early
        exited = False
        exit_reason = ""
        for idx, h in enumerate([0.22, 0.18, 0.16, 0.15, 0.15, 0.14], start=1):
            dec = ctrl.step(
                chunk_text=f"Confirming detail {idx}.",
                think_tokens_used=180 + idx * 25,
                entropy=h,
            )
            if dec.should_close:
                exited = True
                exit_reason = dec.reason
                break
        self.assertTrue(exited)
        self.assertEqual(exit_reason, "eat_entropy_converged")

    def test_trs_skill_retrieval_injection_and_distillation(self) -> None:
        ctrl = TB2.ThinkingBudgetControllerV2()

        # Relevant query retrieves matching skill, injects [Solving Hints], and tightens budget
        plan_hit = ctrl.prepare_turn(
            prompt="Debug pytest AssertionError traceback in parser",
            is_agent_turn=True,
            last_tool_exit_code=1,
            last_tool_name="pytest",
        )
        self.assertEqual(plan_hit.regime, TB2.ThinkingRegime.AGENT_DEBUG_HARD)
        self.assertGreaterEqual(len(plan_hit.retrieved_skills), 1)
        self.assertIn("[Solving Hints]", plan_hit.skill_injection_prompt)
        self.assertIn("[/Solving Hints]", plan_hit.skill_injection_prompt)
        self.assertLess(plan_hit.effective_soft_close_tokens, plan_hit.base_soft_close_tokens)

        # Unrelated nonsense query must NOT inject irrelevant skills
        plan_miss = ctrl.prepare_turn(
            prompt="zxqvbnm plokijuhy",
            regime_override=TB2.ThinkingRegime.CODE_SINGLE,
        )
        self.assertEqual(len(plan_miss.retrieved_skills), 0)
        self.assertEqual(plan_miss.skill_injection_prompt, "")
        self.assertEqual(plan_miss.effective_soft_close_tokens, plan_miss.base_soft_close_tokens)

        # Distill a brand-new skill from a long trace with redundant tail, then retrieve it
        long_trace = (
            "Step 1: Parse the CUDA kernel grid dimensions and shared memory stride.\n"
            "Step 2: Align warp tile size to 32 threads to eliminate bank conflicts.\n"
            "Therefore, pad shared memory array width by +1.\n"
            "Wait, let me double check if +1 padding works for bank width 32.\n"
            "Alternatively, maybe +2? Let me verify again."
        )
        skill = ctrl.skill_memory.distill_and_store(
            query="Eliminate shared memory bank conflicts in CUDA warp kernel",
            reasoning_trace=long_trace,
            regime=TB2.ThinkingRegime.CODE_SINGLE,
            title="CUDA Shared Memory Bank Conflict Padding",
            tokens_saved_ratio=0.58,
        )
        self.assertNotIn("Wait", skill.procedure)
        self.assertNotIn("Alternatively", skill.procedure)

        matches = ctrl.skill_memory.retrieve(
            "How to fix CUDA shared memory bank conflicts in warp kernel?",
            regime=TB2.ThinkingRegime.CODE_SINGLE,
            top_k=2,
        )
        self.assertTrue(any(m.skill.skill_id == skill.skill_id for m in matches))

    def test_quantitative_over_50pct_reduction_with_100pct_critical_recall(self) -> None:
        """Quantitative verification across all 5 regimes:
        - Overall & per-regime thinking token reduction >= 50%
        - Critical reasoning step recall == 100% (zero quality degradation)
        """
        ctrl = TB2.ThinkingBudgetControllerV2()

        scenarios = [
            # 1. AGENT_TOOL_ROUTINE (EN)
            dict(
                prompt="next step after read_file on config.toml",
                is_agent_turn=True,
                last_tool_exit_code=0,
                last_tool_name="read_file",
                chunks=[
                    TB2.TraceChunk("Read config.toml: port=8080, workers=4.", 30, entropy=0.55, is_critical_step=True),
                    TB2.TraceChunk("Therefore, call update_config with workers=8.", 28, entropy=0.25, is_critical_step=True),
                    TB2.TraceChunk("Wait, let me double check if port=8080 is unchanged.", 55, entropy=0.18),
                    TB2.TraceChunk("Alternatively, should I grep for workers across the repo again?", 65, entropy=0.16),
                    TB2.TraceChunk("Just to be sure, let me verify again line by line.", 70, entropy=0.15),
                ],
            ),
            # 2. AGENT_TOOL_ROUTINE (JA)
            dict(
                prompt="ファイル確認の結果から次のステップを実行して",
                is_agent_turn=True,
                last_tool_exit_code=0,
                last_tool_name="grep",
                chunks=[
                    TB2.TraceChunk("grep結果より対象関数は server.py:120 に存在する。", 30, entropy=0.50, is_critical_step=True),
                    TB2.TraceChunk("したがって、次は server.py の110〜140行を読む。", 28, entropy=0.22, is_critical_step=True),
                    TB2.TraceChunk("待って、念のため再確認しよう。", 20, entropy=0.18),
                    TB2.TraceChunk("他のファイルにも同名関数がないか grep 出力をもう一度確認する。", 65, entropy=0.16),
                    TB2.TraceChunk("念押しでヒット件数を再度確認すると、やはり1件のみだった。", 70, entropy=0.15),
                ],
            ),
            # 3. AGENT_DEBUG_HARD (EN)
            dict(
                prompt="Fix AssertionError traceback in test_scheduler.py",
                is_agent_turn=True,
                last_tool_exit_code=1,
                last_tool_name="pytest",
                chunks=[
                    TB2.TraceChunk("Inspecting traceback: scheduler.py:88 raises AssertionError when queue is empty.", 90, entropy=0.95, is_critical_step=True),
                    TB2.TraceChunk("Wait, why was queue empty? Because pop_batch() mutated the shared list in place.", 85, entropy=0.72, is_critical_step=True),
                    TB2.TraceChunk("The root cause is missing copy-on-read in pop_batch(); therefore, slice `batch = list(q[:n])` before mutating.", 95, entropy=0.28, is_critical_step=True),
                    TB2.TraceChunk("Wait, let me double check if slicing handles n > len(q).", 140, entropy=0.19),
                    TB2.TraceChunk("Alternatively, we could use collections.deque, let me think again.", 180, entropy=0.17),
                    TB2.TraceChunk("Just to be sure, let me verify again all callers of pop_batch.", 220, entropy=0.15),
                    TB2.TraceChunk("To be 100% sure, let me re-check the assertion line one more time.", 240, entropy=0.14),
                ],
            ),
            # 4. AGENT_DEBUG_HARD (JA)
            dict(
                prompt="クラッシュの原因調査とバグ修正をお願いします",
                is_agent_turn=True,
                last_tool_exit_code=1,
                last_tool_name="unittest",
                chunks=[
                    TB2.TraceChunk("スタックトレースより cache.py:54 で KeyError が発生している。", 90, entropy=0.92, is_critical_step=True),
                    TB2.TraceChunk("待って、evict() が空辞書に対して popitem() を呼ぶ経路がある。", 85, entropy=0.68, is_critical_step=True),
                    TB2.TraceChunk("原因は容量0時のガード不足。よって、evict() 先頭に `if not self._data: return` を追加する。", 95, entropy=0.26, is_critical_step=True),
                    TB2.TraceChunk("念のため再確認しよう、容量が負の数のケースはあるか。", 160, entropy=0.20),
                    TB2.TraceChunk("ちょっと待って、もう一度確認すると初期化時に max(0, cap) している。", 190, entropy=0.16),
                    TB2.TraceChunk("一応確認として他のメソッドでも空辞書で落ちないか再検証する。", 240, entropy=0.14),
                ],
            ),
            # 5. JA_CHAT
            dict(
                prompt="Pythonのリスト内包表記とジェネレータ式の違いを教えて",
                chunks=[
                    TB2.TraceChunk("リスト内包表記は全要素をメモリに即時展開し、ジェネレータ式は遅延評価で1要素ずつ生成する。", 40, entropy=0.55, is_critical_step=True),
                    TB2.TraceChunk("結論として、大規模データや1回走査ならジェネレータ式、ランダムアクセスが必要ならリスト内包表記を使う。", 45, entropy=0.24, is_critical_step=True),
                    TB2.TraceChunk("待って、念のため再確認しよう。構文は [] と () の違いで合っているか。", 90, entropy=0.18),
                    TB2.TraceChunk("もう一度確認すると、sum() の引数なら外側の括弧を省略できる点も正しい。", 110, entropy=0.15),
                    TB2.TraceChunk("念押しで速度差についても再度確認しておこう。", 120, entropy=0.14),
                ],
            ),
            # 6. JA_CHAT (2)
            dict(
                prompt="Gitのmergeとrebaseの使い分け方法を説明して",
                chunks=[
                    TB2.TraceChunk("mergeは分岐履歴を残したまま統合し、rebaseはコミットを直線的に付け替える。", 42, entropy=0.50, is_critical_step=True),
                    TB2.TraceChunk("したがって、共有ブランチにはmerge、ローカル作業ブランチの整理にはrebaseを使うのが安全。", 44, entropy=0.22, is_critical_step=True),
                    TB2.TraceChunk("念のため確認しよう、force push の注意点は必要か。", 30, entropy=0.17),
                    TB2.TraceChunk("別の方法として squash merge についても一応確認しておく。", 105, entropy=0.15),
                    TB2.TraceChunk("もう一度確認すると、共有ブランチでの rebase 禁止が最重要ポイントだ。", 115, entropy=0.14),
                ],
            ),
            # 7. LONG_DOC_QA (EN)
            dict(
                prompt="Summarize the retention policy from this compliance specification document",
                context_tokens=48000,
                chunks=[
                    TB2.TraceChunk("Located Section 4.2 Data Retention: audit logs kept 365 days, PII purged within 30 days of deletion request.", 70, entropy=0.60, is_critical_step=True),
                    TB2.TraceChunk("In conclusion, retain audit logs for 1 year and purge user PII within 30 days.", 60, entropy=0.24, is_critical_step=True),
                    TB2.TraceChunk("Wait, let me double check Section 4.1 to see if backups have a different window.", 140, entropy=0.18),
                    TB2.TraceChunk("Let me verify again whether 30 days means calendar days or business days.", 160, entropy=0.16),
                    TB2.TraceChunk("Just to be sure, let's check again all appendix notes.", 170, entropy=0.14),
                ],
            ),
            # 8. LONG_DOC_QA (JA)
            dict(
                prompt="この長文仕様書からAPIレート制限の要件を要約してください",
                context_tokens=50000,
                chunks=[
                    TB2.TraceChunk("第5章3節にレート制限定義あり：無料枠60 req/min、有料枠600 req/min、超過時は429とRetry-After返却。", 70, entropy=0.58, is_critical_step=True),
                    TB2.TraceChunk("以上より、無料60/分・有料600/分・超過時429+Retry-Afterが仕様要件である。", 60, entropy=0.22, is_critical_step=True),
                    TB2.TraceChunk("念のため再確認しよう。", 25, entropy=0.17),
                    TB2.TraceChunk("バースト許容の記載が別の節にないか最初から読み直して確認する。", 145, entropy=0.16),
                    TB2.TraceChunk("もう一度確認しよう、ヘッダー名は大文字小文字区別なしだったはず。", 165, entropy=0.15),
                ],
            ),
            # 9. CODE_SINGLE (EN)
            dict(
                prompt="Implement a Python function to merge overlapping intervals",
                chunks=[
                    TB2.TraceChunk("Sort intervals by start time O(n log n); handle empty input returning [].", 80, entropy=0.62, is_critical_step=True),
                    TB2.TraceChunk("Iterate and extend last[-1] = max(last[-1], end) if start <= last[-1], else append. Therefore algorithm is complete.", 85, entropy=0.24, is_critical_step=True),
                    TB2.TraceChunk("Wait, let me double check if intervals with equal start and end work.", 150, entropy=0.18),
                    TB2.TraceChunk("Alternatively, could we use a sweep line algorithm? Let me think again.", 180, entropy=0.16),
                    TB2.TraceChunk("Just to be sure, let me verify again with [(1,3),(2,6),(8,10)].", 190, entropy=0.14),
                ],
            ),
            # 10. CODE_SINGLE (JA)
            dict(
                prompt="Pythonで回文判定の関数を実装してテストを書いて",
                chunks=[
                    TB2.TraceChunk("英数字のみ抽出して小文字化し、前後ポインタまたはスライス s == s[::-1] で判定する。", 80, entropy=0.55, is_critical_step=True),
                    TB2.TraceChunk("よって、`cleaned = ''.join(c.lower() for c in s if c.isalnum())` で `cleaned == cleaned[::-1]` を返す。", 85, entropy=0.22, is_critical_step=True),
                    TB2.TraceChunk("待って、念のため再確認しよう。空文字は回文としてTrueでよいか。", 155, entropy=0.18),
                    TB2.TraceChunk("別の方法として正規表現 re.sub を使う案ももう一度確認しよう。", 175, entropy=0.15),
                    TB2.TraceChunk("念押しでUnicode文字の挙動も再検証しておこう。", 185, entropy=0.14),
                ],
            ),
        ]

        total_base = 0
        total_v2 = 0
        seen_regimes: set[TB2.ThinkingRegime] = set()
        for sc in scenarios:
            rep = TB2.simulate_reasoning_trace(ctrl, **sc)
            seen_regimes.add(rep.regime)
            total_base += rep.baseline_tokens
            total_v2 += rep.v2_tokens
            # Zero quality degradation: every critical step in every scenario preserved
            self.assertEqual(
                rep.critical_recall,
                1.0,
                f"Critical step dropped in {rep.regime}: {rep.critical_steps_preserved}/{rep.critical_steps_total}",
            )
            self.assertTrue(rep.exited_early, f"Expected early exit for {rep.regime}")
            self.assertGreaterEqual(
                rep.token_reduction_ratio,
                0.50,
                f"Expected >=50% reduction in {rep.regime}, got {rep.token_reduction_ratio:.2%}",
            )

        self.assertEqual(seen_regimes, set(TB2.ThinkingRegime))
        overall_reduction = 1.0 - (total_v2 / total_base)
        self.assertGreaterEqual(
            overall_reduction,
            0.50,
            f"Overall reduction {overall_reduction:.2%} fell below 50%",
        )

    def test_zero_premature_exit_on_hard_exploratory_traces(self) -> None:
        """Hard unresolved traces with frequent exploratory 'Wait'/'待って' and high
        entropy must NOT be prematurely closed before reaching the real conclusion.
        """
        ctrl = TB2.ThinkingBudgetControllerV2()
        hard_chunks = [
            TB2.TraceChunk("Step 1: Reproduce deadlock in async worker pool.", 120, entropy=1.10, is_critical_step=True),
            TB2.TraceChunk("Wait, thread dump shows coroutine A waits on lock_1 while holding lock_2.", 140, entropy=0.95, is_critical_step=True),
            TB2.TraceChunk("Hold on, is lock_2 re-entrant? No, asyncio.Lock is not re-entrant.", 130, entropy=0.88, is_critical_step=True),
            TB2.TraceChunk("待って、キャンセル時の finally 節で release 漏れがないかも確認が必要。", 150, entropy=0.82, is_critical_step=True),
            TB2.TraceChunk("Wait, found the real bug: nested acquire in callback -> must invert lock order.", 160, entropy=0.65, is_critical_step=True),
            TB2.TraceChunk("Therefore, enforce canonical lock ordering (lock_1 before lock_2) in both paths.", 140, entropy=0.24, is_critical_step=True),
        ]

        rep = TB2.simulate_reasoning_trace(
            ctrl,
            prompt="Debug intermittent deadlock crash in async worker pool",
            is_agent_turn=True,
            last_tool_exit_code=1,
            last_tool_name="pytest",
            chunks=hard_chunks,
        )
        self.assertEqual(rep.regime, TB2.ThinkingRegime.AGENT_DEBUG_HARD)
        self.assertEqual(rep.critical_recall, 1.0)
        self.assertFalse(rep.exited_early, f"Prematurely exited on hard exploratory trace: {rep.exit_reason}")

    def test_cpu_latency_under_0_5ms(self) -> None:
        """Both prepare_turn() and step() must average strictly < 0.5 ms CPU."""
        ctrl = TB2.ThinkingBudgetControllerV2()

        # Warmup
        ctrl.prepare_turn(prompt="Fix AssertionError traceback in Python parser", is_agent_turn=True, last_tool_exit_code=1, last_tool_name="pytest")
        ctrl.step(chunk_text="Inspecting stack trace.", think_tokens_used=50, entropy=0.8)

        n_iters = 500
        t0 = time.perf_counter()
        for _ in range(n_iters):
            ctrl.prepare_turn(
                prompt="Implement Python binary search algorithm and unit test",
                context_tokens=4096,
            )
        avg_prepare_ms = ((time.perf_counter() - t0) * 1000.0) / n_iters
        self.assertLess(avg_prepare_ms, 0.5, f"prepare_turn too slow: {avg_prepare_ms:.4f} ms")

        ctrl.prepare_turn(prompt="Debug traceback", regime_override=TB2.ThinkingRegime.AGENT_DEBUG_HARD)
        t1 = time.perf_counter()
        for i in range(n_iters):
            ctrl.step(
                chunk_text="Checking frame variables and invariant conditions in loop.",
                think_tokens_used=100 + (i % 50),
                entropy=0.45,
            )
        avg_step_ms = ((time.perf_counter() - t1) * 1000.0) / n_iters
        self.assertLess(avg_step_ms, 0.5, f"step() too slow: {avg_step_ms:.4f} ms")


if __name__ == "__main__":
    unittest.main()
