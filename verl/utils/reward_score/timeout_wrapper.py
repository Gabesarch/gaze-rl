"""Process-based wall-clock timeout wrapper for reward computation."""

from __future__ import annotations

import concurrent.futures
import importlib
import multiprocessing
import threading
import traceback
from typing import Any, Dict

_WALLCLOCK_TIMEOUT_S = 8.0

_executor_lock = threading.Lock()
_executor: concurrent.futures.ProcessPoolExecutor | None = None


def _get_executor() -> concurrent.futures.ProcessPoolExecutor:
    """Lazily create a single-worker process pool using spawn."""
    global _executor
    with _executor_lock:
        if _executor is None:
            ctx = multiprocessing.get_context("spawn")
            _executor = concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=ctx)
        return _executor


def _reset_executor() -> None:
    """Tear down the existing executor to clear any hung worker."""
    global _executor
    with _executor_lock:
        if _executor is not None:
            _executor.shutdown(wait=False, cancel_futures=True)
        _executor = None


def _safe_preview(text: Any, limit: int = 120) -> str:
    try:
        rendered = str(text)
    except Exception:
        rendered = "<unprintable>"
    if len(rendered) > limit:
        return rendered[: limit - 3] + "..."
    return rendered


def _run_compute_score(fn_path: str, fn_name: str, kwargs: Dict[str, Any]):
    module = importlib.import_module(fn_path)
    fn = getattr(module, fn_name)
    return fn(**kwargs)


def compute_score_with_timeout(
    fn_path: str,
    fn_name: str,
    timeout_s: float | None = None,
    **kwargs: Any,
) -> Any:
    """Run compute_score in a subprocess with a wall-clock timeout."""
    timeout = _WALLCLOCK_TIMEOUT_S if timeout_s is None else timeout_s
    executor = _get_executor()
    future = executor.submit(_run_compute_score, fn_path, fn_name, kwargs)
    try:
        return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        print(
            "[math_reward timeout] "
            f"fn={fn_path}.{fn_name} | "
            f"data_source={_safe_preview(kwargs.get('data_source'))} | "
            f"pred={_safe_preview(kwargs.get('solution_str'))} | "
            f"gt={_safe_preview(kwargs.get('ground_truth'))}"
        )
        _reset_executor()
        return {
            "score": 0.0,
            "accuracy": 0.0,
            "format": 0.0,
            "timed_out": True,
        }
    except Exception:
        tb = traceback.format_exc()
        print(f"[math_reward error] fn={fn_path}.{fn_name} | error={_safe_preview(tb)}")
        raise
