from __future__ import annotations

from collections import Counter, deque
import os
from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Event, Thread
import time
from typing import Any, TextIO

from diagvul.annotate.config import ObservabilityConfig
from diagvul.annotate.runs.artifact_io import read_json_object, write_json
from diagvul.annotate.result_protocol import (
    COMPLETED_DECISION_ORDER,
    OUTCOME_ORDER,
    result_outcome,
)
from diagvul.annotate.runs.logging import (
    AnnotationRunLogFiles,
    classify_error,
    sanitize_error_message,
    utc_now_iso as _utc_now_iso,
)
from diagvul.annotate.runs.terminal import (
    AnnotationTerminal,
    ProgressSnapshot,
    progress_line,
)


MONITOR_STATUS_SCHEMA_VERSION = "flow4.annotation_live_status.v2"
_STOP = object()


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _outcomes_log_value(outcomes: dict[str, Any]) -> str:
    return (
        f"A:{int(outcomes.get('accepted') or 0)},"
        f"R:{int(outcomes.get('rejected') or 0)},"
        f"V:{int(outcomes.get('review') or 0)},"
        f"Ex:{int(outcomes.get('excluded') or 0)},"
        f"Error:{int(outcomes.get('error') or 0)}"
    )


def reconcile_stale_annotation_run(
    *,
    log_path: Path,
    status_path: Path,
    run_state_path: Path,
) -> bool:
    """Close a prior attempt whose durable status says running but PID is gone."""

    status_path = Path(status_path)
    log_path = Path(log_path)
    run_state_path = Path(run_state_path)
    if not status_path.is_file():
        return False
    status = read_json_object(status_path)
    if status.get("status") != "running" or bool(status.get("terminal")):
        return False

    previous_pid = int(status.get("pid") or 0)
    if _pid_is_alive(previous_pid):
        raise RuntimeError(
            "Cannot resume an annotation run whose previous process is still alive: "
            f"pid={previous_pid}, status={status_path}"
        )

    detected_at = _utc_now_iso()
    reason = (
        "stale_running_pid_detected: "
        f"pid={previous_pid} is no longer alive; exact external signal unavailable"
    )
    error_type = "ExternalProcessTermination"
    log_files = AnnotationRunLogFiles(
        log_path=log_path,
        status_path=status_path,
        text_enabled=log_path.is_file(),
        status_enabled=True,
        resume=True,
    )
    try:
        log_files.open()
        overall = dict(status.get("overall") or {})
        outcomes = dict(status.get("outcomes") or {})
        log_files.write_event(
            "run_finished",
            status="interrupted",
            reason=reason,
            completed=int(overall.get("completed") or 0),
            total=int(overall.get("total") or 0),
            outcomes=_outcomes_log_value(outcomes),
            error_type=error_type,
            message="Previous process disappeared before its finalizer could run.",
        )
        overall["active"] = 0
        status.update(
            {
                "updated_at": detected_at,
                "status": "interrupted",
                "terminal": True,
                "overall": overall,
                "active_by_node": {},
                "oldest_active_node": None,
                "terminal_error": {
                    "error_type": error_type,
                    "message": reason,
                    "detected_at": detected_at,
                },
            }
        )
        log_files.write_status(status)
    finally:
        log_files.close()

    if run_state_path.is_file():
        run_state = read_json_object(run_state_path)
        if run_state.get("status") == "running":
            run_state.update(
                {
                    "status": "interrupted",
                    "ok": False,
                    "finished_at": status.get("updated_at"),
                    "reconciled_at": detected_at,
                    "terminal_error": {
                        "error_type": error_type,
                        "message": reason,
                    },
                }
            )
            write_json(run_state_path, run_state)
    return True


class AnnotationMonitorError(RuntimeError):
    """Raised when durable run observability can no longer be maintained."""


class AnnotationRunMonitor:
    """Queue-backed live progress, concise text log, and atomic status snapshot."""

    def __init__(
        self,
        *,
        config: ObservabilityConfig,
        run_id: str,
        total_samples: int,
        total_shards: int,
        run_state_path: Path,
        progress_stream: TextIO | None = None,
        resume: bool = False,
        progress_enabled: bool | None = None,
        run_log_enabled: bool | None = None,
    ) -> None:
        self.config = config
        self.run_id = run_id
        self.total_samples = total_samples
        self.total_shards = total_shards
        self.run_state_path = Path(run_state_path)
        self.progress_stream = progress_stream or sys.stderr
        self.resume = resume

        self._terminal_enabled = bool(
            config.enabled
            and config.terminal.enabled
            and progress_enabled is not False
        )
        if progress_enabled is True:
            self._terminal_enabled = bool(config.enabled)
        self._files_enabled = bool(config.enabled and run_log_enabled is not False)
        self._text_log_enabled = bool(
            self._files_enabled and config.files.text_log_enabled
        )
        self._status_enabled = bool(
            self._files_enabled and config.files.status_json_enabled
        )
        self.active = self._terminal_enabled or self._text_log_enabled or self._status_enabled

        self.log_path = config.log_dir / f"{run_id}.log"
        self.status_path = config.log_dir / f"{run_id}.status.json"
        self._log_files = AnnotationRunLogFiles(
            log_path=self.log_path,
            status_path=self.status_path,
            text_enabled=self._text_log_enabled,
            status_enabled=self._status_enabled,
            resume=resume,
        )
        self._terminal = AnnotationTerminal(
            config=config.terminal,
            stream=self.progress_stream,
            enabled=self._terminal_enabled,
        )
        self._queue: Queue[Any] = Queue()
        self._thread: Thread | None = None
        self._failure = Event()
        self._failure_error: BaseException | None = None
        self._started = False
        self._finished = False
        self._attempt = 1

        self._status = "created"
        self._started_wall = _utc_now_iso()
        self._attempt_started_monotonic = time.monotonic()
        self._completed = 0
        self._completed_sample_ids: set[str] = set()
        self._outcomes: Counter[str] = Counter()
        self._error_categories: Counter[str] = Counter()
        self._active_samples: dict[str, float] = {}
        self._active_nodes: dict[str, dict[str, Any]] = {}
        self._completion_times: deque[float] = deque()
        self._last_completed_at: str | None = None
        self._current_shard_id: int | None = None
        self._current_shard_number = 0
        self._current_shard_total = 0
        self._current_shard_completed = 0
        self._current_shard_result: str | None = None
        self._work_unit_label = f"shard=0/{self.total_shards}"
        self._dispatch: dict[str, Any] = {"mode": "shard"}
        self._models: dict[str, dict[str, int]] = {}
        self._terminal_log_fields: dict[str, Any] | None = None

    def output_paths(self) -> dict[str, str]:
        return self._log_files.output_paths()

    def start(self) -> None:
        if not self.active or self._started:
            return
        try:
            if self.resume and self._status_enabled:
                reconcile_stale_annotation_run(
                    log_path=self.log_path,
                    status_path=self.status_path,
                    run_state_path=self.run_state_path,
                )
            self._attempt = self._log_files.open()
            self._write_log(
                "run_resumed" if self.resume else "run_started",
                attempt=self._attempt,
                total=self.total_samples,
                shards=self.total_shards,
                pid=os.getpid(),
            )
            self._status = "running"
            if self._status_enabled:
                self._write_status()
        except Exception:
            self._log_files.close()
            raise

        self._started = True
        self._thread = Thread(
            target=self._consume,
            name=f"annotation-monitor-{self.run_id}",
            daemon=True,
        )
        self._thread.start()

    def emit(self, event: str, **payload: Any) -> None:
        if self.active and self._started and not self._finished:
            self._queue.put({"event": event, **payload})

    def raise_if_failed(self) -> None:
        if not self._failure.is_set():
            return
        detail = str(self._failure_error or "unknown monitor failure")
        raise AnnotationMonitorError(
            f"Annotation run monitor failed; new paid work must stop: {detail}"
        ) from self._failure_error

    def finish(
        self,
        *,
        status: str,
        reason: str,
        error: BaseException | None = None,
        raise_on_failure: bool = True,
    ) -> None:
        if not self.active or not self._started or self._finished:
            return
        self._finished = True
        self._queue.put(
            {
                "event": "terminal",
                "status": status,
                "reason": reason,
                "error_type": type(error).__name__ if error is not None else "",
                "message": str(error or ""),
            }
        )
        self._queue.put(_STOP)
        if self._thread is not None:
            self._thread.join(timeout=10)
            if self._thread.is_alive():
                self._set_failure(TimeoutError("monitor thread did not stop within 10s"))
        if raise_on_failure:
            self.raise_if_failed()

    def _set_failure(self, error: BaseException) -> None:
        if not self._failure.is_set():
            self._failure_error = error
            self._failure.set()

    def _consume(self) -> None:
        next_log = time.monotonic() + self.config.log_progress_seconds
        next_status = time.monotonic() + self.config.status_update_seconds
        try:
            self._start_terminal()
            while True:
                now = time.monotonic()
                timeout = max(0.01, min(0.25, next_log - now, next_status - now))
                try:
                    item = self._queue.get(timeout=timeout)
                except Empty:
                    item = None
                if item is _STOP:
                    self._periodic(force=True)
                    self._write_terminal_log()
                    break
                if isinstance(item, dict):
                    self._handle_event(item)
                now = time.monotonic()
                if now >= next_log:
                    self._write_progress_targets()
                    next_log = now + self.config.log_progress_seconds
                if now >= next_status:
                    if self._status_enabled:
                        self._write_status()
                    next_status = now + self.config.status_update_seconds
                self._refresh_terminal()
        except BaseException as exc:
            self._set_failure(exc)
        finally:
            try:
                self._stop_terminal()
            except BaseException as exc:
                self._set_failure(exc)
            try:
                self._log_files.close()
            except BaseException as exc:
                self._set_failure(exc)

    def _periodic(self, *, force: bool = False) -> None:
        if force:
            self._write_progress_targets()
            if self._status_enabled:
                self._write_status()
            self._refresh_terminal()

    def _handle_event(self, item: dict[str, Any]) -> None:
        event = str(item.get("event") or "")
        if event == "shard_started":
            self._current_shard_id = int(item["shard_id"])
            self._current_shard_number = int(item.get("shard_number") or 0)
            self._current_shard_total = int(item.get("samples") or 0)
            self._current_shard_completed = 0
            self._current_shard_result = str(item.get("result_jsonl") or "") or None
            self._work_unit_label = (
                f"shard={self._current_shard_number}/{self.total_shards}"
            )
            self._dispatch = {
                "mode": "shard",
                "shard_number": self._current_shard_number,
            }
            self._write_log(
                "shard_started",
                shard=self._current_shard_number,
                shards=self.total_shards,
                samples=self._current_shard_total,
            )
        elif event == "shard_partial_restored":
            records = list(item.get("records") or [])
            for record in records:
                self._observe_record(record, restore_usage=True)
            self._write_log(
                "shard_partial_resumed",
                shard=int(item.get("shard_number") or self._current_shard_number),
                reused=int(item.get("reused") or len(records)),
                retry=int(item.get("retry") or 0),
                outcomes=self._outcome_log_value(),
            )
        elif event == "shard_queued":
            records = list(item.get("records") or [])
            for record in records:
                self._observe_record(record, restore_usage=True)
            self._write_log(
                "shard_queued",
                shard=int(item.get("shard_number") or 0),
                samples=int(item.get("samples") or 0),
                reused=int(item.get("reused") or len(records)),
                retry=int(item.get("retry") or 0),
                outcomes=self._outcome_log_value(),
            )
        elif event == "rolling_dispatch_started":
            first_shard = int(item.get("first_shard") or 0)
            last_shard = int(item.get("last_shard") or 0)
            self._current_shard_id = None
            self._current_shard_number = first_shard
            self._current_shard_total = int(item.get("samples") or 0)
            self._current_shard_completed = int(item.get("reused") or 0)
            self._current_shard_result = None
            self._work_unit_label = (
                f"rolling={first_shard}-{last_shard}/{self.total_shards}"
            )
            self._dispatch = {
                "mode": "rolling",
                "first_shard": first_shard,
                "last_shard": last_shard,
                "physical_shards": int(item.get("physical_shards") or 0),
                "workers": int(item.get("workers") or 0),
                "reused": int(item.get("reused") or 0),
                "retry": int(item.get("retry") or 0),
            }
            self._write_log(
                "rolling_dispatch_started",
                first_shard=first_shard,
                last_shard=last_shard,
                physical_shards=self._dispatch["physical_shards"],
                samples=self._current_shard_total,
                reused=self._current_shard_completed,
                retry=self._dispatch["retry"],
                workers=self._dispatch["workers"],
            )
        elif event == "shard_completed":
            for record in item.get("records") or []:
                self._observe_record(record)
            self._write_log(
                "shard_completed",
                shard=int(item.get("shard_number") or self._current_shard_number),
                processed=int(item.get("processed") or self._current_shard_completed),
                outcomes=self._outcome_log_value(),
            )
        elif event == "shard_skipped":
            records = list(item.get("records") or [])
            self._current_shard_id = int(item["shard_id"])
            self._current_shard_number = int(item.get("shard_number") or 0)
            self._current_shard_total = len(records)
            self._current_shard_completed = len(records)
            self._current_shard_result = str(item.get("result_jsonl") or "") or None
            self._work_unit_label = (
                f"shard={self._current_shard_number}/{self.total_shards}"
            )
            self._dispatch = {
                "mode": "shard",
                "shard_number": self._current_shard_number,
            }
            for record in records:
                self._observe_record(record, restore_usage=True)
            self._write_log(
                "shard_skipped",
                shard=self._current_shard_number,
                samples=len(records),
                reason="complete_on_resume",
                outcomes=self._outcome_log_value(),
            )
        elif event == "sample_started":
            sample_id = str(item.get("sample_id") or "")
            self._active_samples[sample_id] = time.monotonic()
        elif event == "sample_finished":
            sample_id = str(item.get("sample_id") or "")
            self._active_samples.pop(sample_id, None)
            for key in [key for key in self._active_nodes if key.startswith(f"{sample_id}:")]:
                self._active_nodes.pop(key, None)
            self._observe_record(item)
            if str(item.get("execution") or "") == "error":
                self._observe_sample_error(item)
        elif event == "node_started":
            sample_id = str(item.get("sample_id") or "")
            node = str(item.get("node") or "unknown")
            self._active_nodes[f"{sample_id}:{node}"] = {
                "sample_id": sample_id,
                "node": node,
                "model": str(item.get("model") or ""),
                "started": time.monotonic(),
            }
        elif event == "node_finished":
            sample_id = str(item.get("sample_id") or "")
            node = str(item.get("node") or "unknown")
            self._active_nodes.pop(f"{sample_id}:{node}", None)
            self._observe_usage(
                model=str(item.get("model") or ""),
                usage=item.get("token_usage") or {},
                request_count=int(item.get("request_count") or 0),
            )
        elif event == "circuit_breaker":
            self._write_log(
                "circuit_breaker",
                reason=str(item.get("reason") or "unknown"),
                processed=int(item.get("processed") or 0),
                errors=int(item.get("errors") or 0),
            )
        elif event == "terminal":
            self._status = str(item.get("status") or "failed")
            self._active_samples.clear()
            self._active_nodes.clear()
            self._terminal_log_fields = {
                "status": self._status,
                "reason": sanitize_error_message(
                    item.get("reason") or "unspecified",
                    max_chars=self.config.error_message_max_chars,
                ),
                "completed": self._completed,
                "total": self.total_samples,
                "outcomes": self._outcome_log_value(),
            }
            if item.get("error_type"):
                self._terminal_log_fields["error_type"] = str(item["error_type"])
                self._terminal_log_fields["message"] = sanitize_error_message(
                    item.get("message"),
                    max_chars=self.config.error_message_max_chars,
                )

    def _observe_record(self, record: dict[str, Any], *, restore_usage: bool = False) -> None:
        sample_id = str(record.get("sample_id") or record.get("id") or "")
        if sample_id and sample_id in self._completed_sample_ids:
            return
        outcome = result_outcome(record)
        if sample_id:
            self._completed_sample_ids.add(sample_id)
        self._completed += 1
        self._current_shard_completed = min(
            self._current_shard_total,
            self._current_shard_completed + 1,
        )
        self._outcomes[outcome] += 1
        if not restore_usage:
            now = time.monotonic()
            self._completion_times.append(now)
            self._last_completed_at = _utc_now_iso()
            self._trim_rate_window(now)
        if restore_usage:
            for metric in record.get("node_metrics") or []:
                self._observe_usage(
                    model=str(metric.get("model") or ""),
                    usage=metric.get("token_usage") or {},
                )

    def _observe_usage(
        self,
        *,
        model: str,
        usage: dict[str, Any],
        request_count: int = 0,
    ) -> None:
        if not model:
            return
        row = self._models.setdefault(
            model,
            {"model_calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        )
        calls = int(usage.get("model_calls") or 0) or request_count
        row["model_calls"] += calls
        for field in ["input_tokens", "output_tokens", "total_tokens"]:
            value = usage.get(field)
            if value is not None:
                row[field] += int(value)

    def _observe_sample_error(self, item: dict[str, Any]) -> None:
        error_type = str(item.get("error_type") or "UnknownError")
        node = str(item.get("node") or item.get("stop_node") or "workflow")
        category = classify_error(
            error_type=error_type,
            message=item.get("message"),
            node=node,
        )
        self._error_categories[category] += 1

    def _write_terminal_log(self) -> None:
        fields = self._terminal_log_fields or {
            "status": self._status,
            "reason": "monitor_stopped_without_terminal_event",
            "completed": self._completed,
            "total": self.total_samples,
            "outcomes": self._outcome_log_value(),
        }
        self._write_log("run_finished", **fields)

    def _outcome_log_value(self) -> str:
        return _outcomes_log_value(dict(self._outcomes))

    def _trim_rate_window(self, now: float) -> None:
        cutoff = now - self.config.rate_window_seconds
        while self._completion_times and self._completion_times[0] < cutoff:
            self._completion_times.popleft()

    def _rate_and_eta(self) -> tuple[float, float | None]:
        now = time.monotonic()
        self._trim_rate_window(now)
        if not self._completion_times:
            return 0.0, None
        window_start = max(
            self._attempt_started_monotonic,
            now - self.config.rate_window_seconds,
        )
        elapsed = max(now - window_start, 1.0)
        rate = len(self._completion_times) / elapsed
        eta = None
        if (
            len(self._completion_times) >= self.config.eta_min_completed_samples
            and rate > 0
        ):
            eta = max(self.total_samples - self._completed, 0) / rate
        return rate, eta

    def _oldest_node(self) -> dict[str, Any] | None:
        if not self._active_nodes:
            return None
        node = min(self._active_nodes.values(), key=lambda item: float(item["started"]))
        return {
            "sample_id": node["sample_id"],
            "node": node["node"],
            "elapsed_seconds": round(time.monotonic() - float(node["started"]), 3),
        }

    def _snapshot(self) -> dict[str, Any]:
        rate, eta = self._rate_and_eta()
        active_by_node = Counter(
            str(item["node"]) for item in self._active_nodes.values()
        )
        return {
            "schema_version": MONITOR_STATUS_SCHEMA_VERSION,
            "run_id": self.run_id,
            "pid": os.getpid(),
            "attempt": self._attempt,
            "updated_at": _utc_now_iso(),
            "started_at": self._started_wall,
            "status": self._status,
            "terminal": self._status not in {"created", "running"},
            "overall": {
                "completed": self._completed,
                "total": self.total_samples,
                "percent": round(100 * self._completed / self.total_samples, 3)
                if self.total_samples
                else 0.0,
                "active": len(self._active_samples),
            },
            "current_shard": {
                "id": self._current_shard_id,
                "number": self._current_shard_number,
                "shards": self.total_shards,
                "completed": self._current_shard_completed,
                "total": self._current_shard_total,
                "result_jsonl": self._current_shard_result,
            },
            "dispatch": dict(self._dispatch),
            "decisions": {
                key: self._outcomes[key] for key in COMPLETED_DECISION_ORDER
            },
            "error_count": self._outcomes["error"],
            "outcomes": {key: self._outcomes[key] for key in OUTCOME_ORDER},
            "errors_by_category": dict(sorted(self._error_categories.items())),
            "active_by_node": dict(sorted(active_by_node.items())),
            "oldest_active_node": self._oldest_node(),
            "throughput": {
                "samples_per_second": round(rate, 6),
                "rate_window_seconds": self.config.rate_window_seconds,
                "eta_seconds": round(eta, 3) if eta is not None else None,
                "last_completed_at": self._last_completed_at,
            },
            "models": {key: dict(value) for key, value in sorted(self._models.items())},
            "paths": {
                "run_state": str(self.run_state_path),
                "run_log": str(self.log_path) if self._text_log_enabled else None,
                "live_status": str(self.status_path) if self._status_enabled else None,
                "current_shard_result": self._current_shard_result,
            },
        }

    def _write_status(self) -> None:
        self._log_files.write_status(self._snapshot())

    def _progress_snapshot(self) -> ProgressSnapshot:
        rate, eta = self._rate_and_eta()
        return ProgressSnapshot(
            run_id=self.run_id,
            completed=self._completed,
            total_samples=self.total_samples,
            current_shard_number=self._current_shard_number,
            total_shards=self.total_shards,
            current_shard_completed=self._current_shard_completed,
            current_shard_total=self._current_shard_total,
            work_unit_label=self._work_unit_label,
            active_samples=len(self._active_samples),
            outcomes={key: self._outcomes[key] for key in OUTCOME_ORDER},
            model_calls=sum(row["model_calls"] for row in self._models.values()),
            total_tokens=sum(row["total_tokens"] for row in self._models.values()),
            rate=rate,
            eta_seconds=eta,
            oldest_node=self._oldest_node(),
            static_bars=self.config.files.static_progress_bar_enabled,
            bar_width=self.config.terminal.bar_width,
        )

    def _write_progress_targets(self) -> None:
        line = self._progress_line()
        if self._text_log_enabled:
            self._write_log("progress", raw_fields=line)
        self._terminal.write_plain_progress(line)

    def _progress_line(self) -> str:
        return progress_line(self._progress_snapshot())

    def _write_log(
        self,
        event: str,
        *,
        log_level: str = "INFO",
        raw_fields: str | None = None,
        **fields: Any,
    ) -> None:
        self._log_files.write_event(
            event,
            log_level=log_level,
            raw_fields=raw_fields,
            **fields,
        )

    def _start_terminal(self) -> None:
        self._terminal.start(self._progress_snapshot())

    def _refresh_terminal(self) -> None:
        self._terminal.refresh(self._progress_snapshot())

    def _stop_terminal(self) -> None:
        self._terminal.stop(self._progress_snapshot())
