from __future__ import annotations

from collections import Counter
import re
from typing import Any

from diagvul.annotate.config import CircuitBreakerConfig

SHARD_CIRCUIT_BREAKER_SIGNATURE_MESSAGE_CHARS = 120

_FATAL_ERROR_TYPES = {
    "AuthenticationError",
    "FileNotFoundError",
    "ModuleNotFoundError",
    "NotFoundError",
    "PermissionDeniedError",
}
_WRAPPED_ERROR_TYPE = re.compile(
    r"(?:^|,\s*)error_type=([A-Za-z][A-Za-z0-9_.]*)"
)


def _compact_error_message(value: Any, *, limit: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[:limit]


def sample_result_root_error(sample_result: dict[str, Any]) -> dict[str, Any]:
    error_payload = sample_result.get("error")
    if isinstance(error_payload, dict):
        return error_payload

    candidates = [
        error
        for error in sample_result.get("errors") or []
        if isinstance(error, dict)
    ]
    for error in candidates:
        if error.get("error_type") != "SkippedDueToDependencyError":
            return error
    if candidates:
        return candidates[0]

    state = sample_result.get("state") or {}
    return {
        "sample_id": str(sample_result.get("sample_id") or ""),
        "agent_role": str(state.get("stop_node") or ""),
        "error_type": "UnknownError",
        "message": "sample_result ok=false without error payload",
    }


def _error_signature(error: dict[str, Any]) -> str:
    stop_node = str(
        error.get("agent_role")
        or error.get("agent")
        or error.get("gate")
        or ""
    )
    error_type = str(error.get("error_type") or "UnknownError")
    message = _compact_error_message(
        error.get("message"),
        limit=SHARD_CIRCUIT_BREAKER_SIGNATURE_MESSAGE_CHARS,
    )
    return f"{error_type}|{stop_node}|{message}"


def _is_fatal_error(error: dict[str, Any]) -> bool:
    error_type = str(error.get("error_type") or "")
    if error_type in _FATAL_ERROR_TYPES:
        return True

    message_text = str(error.get("message") or "")
    wrapped = _WRAPPED_ERROR_TYPE.search(message_text)
    if wrapped is not None:
        # AgentInvocationError embeds the provider/validation exception type before
        # its message. Trust that typed envelope instead of scanning raw model
        # output, whose code/prose may legitimately contain phrases such as
        # "model" and "not exist".
        return wrapped.group(1).rsplit(".", 1)[-1] in _FATAL_ERROR_TYPES

    message = message_text.lower()
    if not message:
        return False
    api_key_problem = "api key" in message and any(
        marker in message
        for marker in ["invalid", "incorrect", "missing", "not provided"]
    )
    auth_problem = any(
        marker in message
        for marker in [
            "unauthorized",
            "permission denied",
            "forbidden",
            "status code 401",
            "status_code=401",
            "http 401",
            "status code 403",
            "status_code=403",
            "http 403",
        ]
    )
    model_missing = any(
        marker in message
        for marker in [
            "model_not_found",
            "requested model was not found",
            "requested model does not exist",
        ]
    )
    return api_key_problem or auth_problem or model_missing


class ShardCircuitBreaker:
    def __init__(self, config: CircuitBreakerConfig) -> None:
        self.config = config
        self.processed = 0
        self.error_count = 0
        self.consecutive_error_count = 0
        self.signature_counts: Counter[str] = Counter()
        self.tripped = False
        self.trip: dict[str, Any] | None = None

    def observe(self, sample_result: dict[str, Any]) -> None:
        if self.tripped:
            return

        self.processed += 1
        if sample_result["ok"]:
            self.consecutive_error_count = 0
            return

        self.error_count += 1
        self.consecutive_error_count += 1
        root_error = sample_result_root_error(sample_result)
        signature = _error_signature(root_error)
        self.signature_counts[signature] += 1

        if _is_fatal_error(root_error):
            self._trip(
                reason="fatal_error",
                signature=signature,
                error=root_error,
                message="Fatal service/configuration error observed once.",
            )
            return

        if self.consecutive_error_count >= self.config.consecutive_errors:
            self._trip(
                reason="consecutive_errors",
                signature=signature,
                error=root_error,
                message=(
                    "Too many consecutive sample failures in this execution window: "
                    f"{self.consecutive_error_count}."
                ),
            )
            return

        if self.processed < self.config.min_processed:
            return

        signature_count = self.signature_counts[signature]
        signature_error_rate = signature_count / self.processed
        if (
            signature_count >= self.config.signature_errors
            and signature_error_rate >= self.config.signature_error_rate
        ):
            self._trip(
                reason="signature_error_density",
                signature=signature,
                error=root_error,
                message=(
                    "Same error is too dense in the current execution window: "
                    f"{signature_count}/{self.processed}."
                ),
            )
            return

        total_error_rate = self.error_count / self.processed
        if total_error_rate >= self.config.total_error_rate:
            self._trip(
                reason="total_error_rate",
                signature=signature,
                error=root_error,
                message=(
                    "Execution-window error rate is too high: "
                    f"{self.error_count}/{self.processed}."
                ),
            )

    def _trip(
        self,
        *,
        reason: str,
        signature: str,
        error: dict[str, Any],
        message: str,
    ) -> None:
        self.tripped = True
        self.trip = {
            "reason": reason,
            "message": message,
            "processed_at_trip": self.processed,
            "error_count_at_trip": self.error_count,
            "error_rate_at_trip": round(self.error_count / self.processed, 6)
            if self.processed
            else 0.0,
            "consecutive_error_count_at_trip": self.consecutive_error_count,
            "signature": signature,
            "signature_count_at_trip": self.signature_counts[signature],
            "sample_id": str(error.get("sample_id") or ""),
            "stop_node": str(
                error.get("agent_role")
                or error.get("agent")
                or error.get("gate")
                or ""
            ),
            "error_type": str(error.get("error_type") or "UnknownError"),
            "error_message": _compact_error_message(error.get("message"), limit=500),
        }

    def snapshot(
        self,
        *,
        total_rows: int,
        recorded_processed: int | None = None,
    ) -> dict[str, Any]:
        processed = self.processed if recorded_processed is None else recorded_processed
        payload: dict[str, Any] = {
            "enabled": True,
            "tripped": self.tripped,
            "processed": processed,
            "observed_processed": self.processed,
            "error_count": self.error_count,
            "error_rate": round(self.error_count / self.processed, 6)
            if self.processed
            else 0.0,
            "consecutive_error_count": self.consecutive_error_count,
            "unprocessed_count": max(total_rows - processed, 0),
            "thresholds": {
                "min_processed": self.config.min_processed,
                "consecutive_errors": self.config.consecutive_errors,
                "signature_errors": self.config.signature_errors,
                "signature_error_rate": self.config.signature_error_rate,
                "total_error_rate": self.config.total_error_rate,
            },
            "top_error_signatures": [
                {"signature": signature, "count": count}
                for signature, count in self.signature_counts.most_common(5)
            ],
        }
        if self.trip is not None:
            payload.update(self.trip)
        return payload
