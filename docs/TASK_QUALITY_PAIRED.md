# Compare paired task-quality reports offline

Collect both arms with the same harness revision, task dataset, token and
thinking budgets, sampling settings, stream mode and seed. For an intended
weight change, label the arms and retain actual model/PLE/LoRA digests, server
configuration, and effective caps with the run. A model name in a report does
not verify the loaded weights or what the server enforced.

On saved reports:

```sh
python3 tools/task_quality_harness.py --compare-reports baseline.json candidate.json
```

For a custom task suite, pass the original file with `--dataset`. The command
reads only the three input files. It does not call a server, run generated
code, regrade answers, or change existing task scores and fidelity gates.
Reports predating tracked thinking/stream options and versioned scoring must
be collected again; the comparison does not assume old defaults. The input
budgets, seed, options, full task SHA-256 and every task/repeat result must
match the comparison contract, including both arms covering the entire suite.

Read `domains.ja`, `domains.code` and `domains.reason` separately. Each
reports raw paired pass counts and the exact task/repeat gain and loss lists.
An improvement in one domain cannot hide a regression in another. Exit 0
means the reports could be compared; it is not an acceptance verdict. Exit
2 means the comparison was invalid and no result was emitted. The built-in
18 tasks are a screening suite, not a substitute for representative held-out
tests or confidence intervals. Additional repeats with the same seed are not
independent trials.
