from pathlib import Path

import pytest


@pytest.mark.parametrize("length", [6, 7])
def test_sc_preserves_tokens_across_context_windows(monkeypatch, length):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "evaluation"))
    from eval_utils import truncate_input

    tokens = list(range(length))
    windows = truncate_input(tokens, 3, manner="sc")
    assert [token for window in windows for token in window] == tokens
    assert [len(window) for window in windows] == ([3, 3] if length == 6 else [3, 3, 1])
    assert truncate_input(tokens, 3, manner="middle") == [0, length - 2, length - 1]
