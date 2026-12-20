"""Tests for Ollama runtime option wiring (num_ctx / num_gpu / num_thread)."""

from __future__ import annotations

from openjarvis.engine.ollama import _ollama_keep_alive, _ollama_request_options


def test_with_explicit_runtime_kwargs() -> None:
    opts = _ollama_request_options(
        temperature=0.5,
        max_tokens=512,
        kwargs={"num_ctx": 64000, "num_gpu": 12},
    )
    assert opts["num_ctx"] == 64000
    assert opts["num_gpu"] == 12


def test_default_num_ctx_when_omitted(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setenv("JARVIS_NUM_CTX", "24576")
    opts = _ollama_request_options(
        temperature=0.7,
        max_tokens=1024,
        kwargs={},
    )
    assert opts["num_ctx"] == 24576
    assert "num_gpu" not in opts


def test_default_keep_alive() -> None:
    assert _ollama_keep_alive({}) == "10m"


def test_keep_alive_from_environment(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setenv("JARVIS_KEEP_ALIVE", "30m")
    assert _ollama_keep_alive({}) == "30m"


def test_explicit_keep_alive_overrides_environment(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setenv("JARVIS_KEEP_ALIVE", "30m")
    assert _ollama_keep_alive({"keep_alive": "1h"}) == "1h"


def test_num_thread_when_explicitly_set() -> None:
    opts = _ollama_request_options(
        temperature=0.7,
        max_tokens=1024,
        kwargs={"num_thread": 4},
    )
    assert opts["num_thread"] == 4


def test_num_thread_omitted_by_default() -> None:
    opts = _ollama_request_options(
        temperature=0.7,
        max_tokens=1024,
        kwargs={},
    )
    assert "num_thread" not in opts


def test_num_thread_from_environment(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setenv("JARVIS_NUM_THREAD", "4")
    opts = _ollama_request_options(
        temperature=0.7,
        max_tokens=1024,
        kwargs={},
    )
    assert opts["num_thread"] == 4


def test_explicit_num_thread_overrides_environment(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setenv("JARVIS_NUM_THREAD", "8")
    opts = _ollama_request_options(
        temperature=0.7,
        max_tokens=1024,
        kwargs={"num_thread": 4},
    )
    assert opts["num_thread"] == 4


def test_invalid_num_thread_environment_is_ignored(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setenv("JARVIS_NUM_THREAD", "invalid")
    opts = _ollama_request_options(
        temperature=0.7,
        max_tokens=1024,
        kwargs={},
    )
    assert "num_thread" not in opts


def test_nonpositive_num_thread_environment_is_ignored(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setenv("JARVIS_NUM_THREAD", "0")
    opts = _ollama_request_options(
        temperature=0.7,
        max_tokens=1024,
        kwargs={},
    )
    assert "num_thread" not in opts
