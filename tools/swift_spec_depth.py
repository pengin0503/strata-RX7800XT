"""Native Swift MTP width contrasts, isolated from suffix lookup."""
import re

SPEC_ARMS = {'spec-2': 2, 'spec-4': 4}
_SPEC_LINE = re.compile(
    r'^speculation[ \t]+(\d+) rounds of (\d+), drafts accepted (\d+) of (\d+) '
    r'\((\d+(?:\.\d+)?)\), (\d+(?:\.\d+)?) tokens per round[ \t]*$', re.M)


def spec_settings(arm, side):
    if side not in ('A', 'B') or (arm.startswith('spec-') and arm not in SPEC_ARMS):
        raise ValueError('unsupported native MTP contrast')
    if arm in SPEC_ARMS:
        return (3 if side == 'A' else SPEC_ARMS[arm], 0)
    return 3, (4 if arm == 'autosam' else 3)


def read_speculation(text, expected_width):
    rows = _SPEC_LINE.findall(text)
    if len(rows) != 1:
        raise ValueError('missing or ambiguous speculative dispatch summary')
    rounds, width, accepted, offered = map(int, rows[0][:4])
    if not (width == expected_width and width >= 2 and rounds >= 1 and 0 <= accepted <= offered
            and 0 < offered <= rounds * (width - 1)):
        raise ValueError('invalid speculative dispatch width or counts')
    acceptance = accepted / offered
    tokens_per_round = 1 + accepted / rounds
    if (abs(float(rows[0][4]) - acceptance) > 0.000501 or
            abs(float(rows[0][5]) - tokens_per_round) > 0.005001):
        raise ValueError('inconsistent speculative summary ratios')
    return dict(width=width, rounds=rounds, accepted=accepted, offered=offered,
                acceptance=acceptance, tokens_per_round=tokens_per_round)
