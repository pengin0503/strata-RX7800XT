from pathlib import Path
import sys
import unittest

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from glimmer_short_answer_ab import equation_answer


class EquationAnswerTests(unittest.TestCase):
    def test_balanced_scores_show_regressions(self):
        import glimmer_short_answer_ab as ab
        from unittest.mock import patch
        from contextlib import redirect_stdout
        from io import StringIO
        answers = {prompt: (case, answer) for case, prompt, answer in ab.CASES}
        def generate(args, prompt, direct, before):
            case, answer = answers[prompt]
            return (answer if case.startswith("logic") != direct else "wrong", 1)
        buf = StringIO()
        with patch("sys.argv", ["ab", "--model", "m", "--dflash-model", "d"]), \
                patch.object(ab, "read_vmstat_swap", return_value=(0, 0)), \
                patch.object(ab, "read_swap_used_kb", return_value=0), \
                patch.object(ab, "generate", generate), redirect_stdout(buf):
            ab.main()
        for line in ("ja raw=0/4 direct=4/4", "code raw=0/4 direct=4/4", "logic raw=4/4 direct=0/4"):
            self.assertIn(line, buf.getvalue().splitlines())

    def test_single_problem_does_not_score_or_accept_truncation(self):
        import glimmer_short_answer_ab as ab
        from unittest.mock import patch
        from types import SimpleNamespace
        from contextlib import redirect_stdout
        from io import StringIO
        args = ["runner", "--model", "m", "--dflash-model", "d", "--calculate", "A calculation"]
        for count in (9, 48):
            stdout = f"  Decode : {count-1} tok in 100.0 ms\n  Output : (8*6-5+2-6)\n"
            with patch("sys.argv", args), patch.object(ab, "read_vmstat_swap", return_value=(0, 0)), \
                    patch.object(ab, "read_swap_used_kb", return_value=0), \
                    patch.object(ab.subprocess, "run", return_value=SimpleNamespace(stdout=stdout)) as run, \
                    redirect_stdout(StringIO()) as buf:
                if count == 48:
                    with self.assertRaisesRegex(ValueError, "complete"):
                        ab.main()
                else:
                    ab.main()
                    self.assertEqual(buf.getvalue().strip(), "(8*6-5+2-6) = 39")
                self.assertEqual(run.call_count, 1)

    def test_expression_policy_has_no_answer_suffix(self):
        from glimmer_short_answer_ab import calculated_answer
        for expr, answer in [("8×6−5+2−6", "39"), ("1000 - (3*135+2*98)", "399"),
                             (" (3 - 7) * 2 ", "-8")]:
            self.assertEqual(calculated_answer(expr, expression_only=True), answer)
        for bad in ("39", "3+2=5", "3+2\n+7", "1.0*2", "1+?", "x + 2",
                    "5/0", "2**99", "(34)", "-8", "4-", "1"*129):
            self.assertIsNone(calculated_answer(bad, expression_only=True))

    def test_recompute_integer_only(self):
        from glimmer_short_answer_ab import calculated_answer
        self.assertEqual(calculated_answer("(8×6 − 5 + 2 - 6) = 43"), "39")
        for bad in ("2**100 = 2", "7/2 = 3", "8+3 = x", "1.2*3 = 4",
                    "1"*129 + " = 3", "1+2=3=4", "3+2=5\n4+3=7"):
            self.assertIsNone(calculated_answer(bad))

    def test_numeric_diagnostic_keeps_strict_format_separate(self):
        from glimmer_short_answer_ab import final_integer
        for output, value in [("39", "39"), ("2*3-9 = 6-9 = -3", "-3"), ("(48+35)*5-17=398", "398")]:
            self.assertEqual(final_integer(output), value)
        for output in ("3 or 39", "3.39", "3+39", "3 = 39 boxes", "3=39\n3=39", "x=39"):
            self.assertIsNone(final_integer(output))

    def test_only_one_explicit_result(self):
        self.assertEqual(equation_answer("8 * 6 - 5 + 2 - 6 = 39\n"), "39")
        self.assertEqual(equation_answer("3 − 5 = -2"), "-2")
        for invalid in ("39", "39 or 23", "1 = 2 = 3", "2+2 = 4 units",
                        "2+2 = 4\n3+3 = 6", "2+2 = 4.5", "x = 4", "= 4"):
            self.assertIsNone(equation_answer(invalid))


if __name__ == "__main__":
    unittest.main()
