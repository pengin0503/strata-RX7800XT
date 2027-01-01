"""Tiny self-contained handoff used by reader, writer and real entrypoint tests."""
from pathlib import Path

BASE = """# Next Action

[AGENTS.md](../AGENTS.md) is policy; the first NOW row is the task.

## Next Action Queue

| 状態 | ID | 作業 | 完了条件 | 根拠・入口 |
| --- | --- | --- | --- | --- |
| NOW | PLAN | Select the route | Compare exact output | [Evidence](source.md#proof) |
| NEXT | YIELD | Measure yield | Match stopping policy | [Evidence](source.md) |
| BOARD | AB | Run on board | Check parity | [Evidence](source.md) |

## Current Records

| 状態 | ID | 実装・観測済み | 制約・再開条件 | 根拠 |
| --- | --- | --- | --- | --- |
| HOST | FIX | Fix already shipped | Board run outstanding | [Evidence](source.md) |

## References

- [Evidence](source.md)
"""


def make(root: Path):
    (root / "docs").mkdir(exist_ok=True)
    (root / "AGENTS.md").write_text("# Policy\n")
    (root / "docs/source.md").write_text("# Proof\n")
    (root / "docs/NEXT_ACTION.md").write_text(BASE)
