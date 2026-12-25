"""Regression tests for the self-improve safety guards.

These lock in the exact production incident from the project history: DOT's self-improve
loop renamed a TASKS key (`"d"` -> `"e"`) in a way that was syntactically valid and passed
`ast.parse()`, but left `TASK_ORDER` still referencing `"d"`. The mismatch only surfaced
at runtime as a KeyError that 500'd the whole /api/status endpoint for hours.

`check_task_integrity` is the guard that must catch this *before* a commit is proposed.
"""
import ast


def test_current_source_is_self_consistent(dot):
    # the live file must always pass its own integrity check
    assert dot.check_task_integrity(_read_index(dot)) is None


def test_renamed_task_key_is_flagged(dot):
    """Simulate the real incident: rename a TASKS key but not TASK_ORDER."""
    src = _read_index(dot)
    broken = src.replace('"d": [(x, math.sin(3 * x)', '"e": [(x, math.sin(3 * x)', 1)
    assert broken != src  # sanity: the substitution actually happened
    # still valid Python — this is why ast.parse alone was not enough
    ast.parse(broken)
    warning = dot.check_task_integrity(broken)
    assert warning is not None
    assert "TASK_ORDER" in warning


def test_consistent_rename_of_both_is_not_flagged(dot):
    """Renaming the key in BOTH TASKS and TASK_ORDER is a legitimate change."""
    src = _read_index(dot)
    fixed = src.replace('"d": [(x, math.sin(3 * x)', '"z": [(x, math.sin(3 * x)', 1)
    fixed = fixed.replace('TASK_ORDER = ["a", "b", "c", "d"]',
                          'TASK_ORDER = ["a", "b", "c", "z"]', 1)
    assert dot.check_task_integrity(fixed) is None


def test_extract_tasks_code_round_trips(dot):
    src = _read_index(dot)
    block = dot.extract_tasks_code(src)
    assert block.startswith("TASKS = {")
    assert block.rstrip().endswith("}")
    # the extracted block is valid on its own
    ast.parse("import math\n_XS = []\n" + block)


# ── helpers ─────────────────────────────────────────────────────────────────

def _index_path():
    import os
    return os.path.join(os.path.dirname(__file__), os.pardir, "api", "index.py")


def _read_index(dot):
    with open(_index_path(), encoding="utf-8") as fh:
        return fh.read()
