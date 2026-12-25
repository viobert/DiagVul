from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, TextIO

from diagvul.annotate.runs.artifact_io import write_json


_SENSITIVE_ASSIGNMENT = re.compile(
    r"(?i)\b(api[-_ ]?key|authorization|access[-_ ]?token|token)\b"
    r"\s*[:=]\s*[^\s,;]+"
)
_BEARER_TOKEN = re.compile(r"(?i)\bbearer\s+[^\s,;]+")
_KEY_LIKE_TOKEN = re.compile(r"\bsk-[A-Za-z0-9_-]{10,}\b")
_PAYLOAD_MARKER = re.compile(
    r"(?i)\b(raw_provider_responses?|raw_response|response_body|request_body|"
    r"model_response|messages|prompt)\b\s*[:=]"
)
_RATE_LIMIT_STATUS = re.compile(
    r"(?i)(?:http(?:\s+status)?|status(?:\s+code)?|status_code|error\s+code)"
    r"\s*[:=]?\s*429\b|\b429\b\s+(?:too\s+many\s+requests|rate[\s_-]*limit)"
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def classify_error(*, error_type: Any, message: Any, node: Any = "") -> str:
    error_type_text = str(error_type or "").lower()
    message_text = str(message or "").lower()
    error_text = f"{error_type_text} {message_text}"
    node_text = str(node or "").lower()
    if (
        "ratelimit" in error_type_text
        or any(
            marker in message_text
            for marker in ["rate limit", "rate_limit", "ratelimit", "too many requests"]
        )
        or _RATE_LIMIT_STATUS.search(message_text) is not None
    ):
        return "rate_limited"
    if any(
        marker in error_text
        for marker in [
            "structured output",
            "structured_response",
            "invalidagentoutput",
            "validationerror",
            "model call limit",
            "modelcalllimit",
            "toolmessage",
            "tool call",
        ]
    ):
        return "structured_output"
    if (
        node_text.startswith("cwe_")
        and node_text != "cwe_candidate_validator"
    ) or any(marker in error_text for marker in ["vllm", "18081", "18082"]):
        return "cwe_local_service"
    if "timeout" in error_type_text or any(
        marker in message_text
        for marker in [
            "timed out",
            "timeout error",
            "timeouterror",
            "error_type=apitimeout",
            "error_type=nodetimeout",
        ]
    ):
        return "timeout"
    if any(
        marker in error_text
        for marker in [
            "provider",
            "http 4",
            "http 5",
            "status code",
            "connectionerror",
            "authenticationerror",
        ]
    ):
        return "provider"
    return "other"


def sanitize_error_message(value: Any, *, max_chars: int) -> str:
    text = " ".join(str(value or "").split())
    text = _SENSITIVE_ASSIGNMENT.sub(lambda match: f"{match.group(1)}=<redacted>", text)
    text = _BEARER_TOKEN.sub("Bearer <redacted>", text)
    text = _KEY_LIKE_TOKEN.sub("<redacted-key>", text)
    payload_match = _PAYLOAD_MARKER.search(text)
    if payload_match is not None:
        marker = payload_match.group(1)
        text = f"{text[:payload_match.start()].rstrip()} {marker}=<omitted>".strip()
    if len(text) <= max_chars:
        return text
    return f"{text[: max_chars - 3]}..."


class AnnotationRunLogFiles:
    """Own the durable text log and atomic live-status snapshot."""

    def __init__(
        self,
        *,
        log_path: Path,
        status_path: Path,
        text_enabled: bool,
        status_enabled: bool,
        resume: bool,
    ) -> None:
        self.log_path = Path(log_path)
        self.status_path = Path(status_path)
        self.text_enabled = text_enabled
        self.status_enabled = status_enabled
        self.resume = resume
        self._log_handle: TextIO | None = None

    def output_paths(self) -> dict[str, str]:
        outputs: dict[str, str] = {}
        if self.text_enabled:
            outputs["run_log"] = str(self.log_path)
        if self.status_enabled:
            outputs["live_status"] = str(self.status_path)
        return outputs

    def open(self) -> int:
        enabled_paths = [
            path
            for enabled, path in [
                (self.text_enabled, self.log_path),
                (self.status_enabled, self.status_path),
            ]
            if enabled
        ]
        if enabled_paths:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

        attempt = 1
        if not self.resume:
            collisions = [path for path in enabled_paths if path.exists()]
            if collisions:
                raise FileExistsError(
                    "Refusing to mix a new annotation run with existing log files: "
                    f"{collisions}"
                )
        else:
            existing_paths = [path for path in enabled_paths if path.exists()]
            if existing_paths and len(existing_paths) != len(enabled_paths):
                raise FileNotFoundError(
                    "Cannot resume with an incomplete annotation log pair: "
                    f"expected={enabled_paths}, existing={existing_paths}"
                )
            if self.status_path.is_file():
                try:
                    previous = json.loads(self.status_path.read_text(encoding="utf-8"))
                    attempt = int(previous.get("attempt") or 0) + 1
                except (OSError, ValueError, TypeError) as exc:
                    raise ValueError(
                        f"Cannot resume from invalid live status: {self.status_path}"
                    ) from exc
            elif self.log_path.is_file():
                previous_log = self.log_path.read_text(encoding="utf-8")
                attempt = (
                    previous_log.count("event=run_started")
                    + previous_log.count("event=run_resumed")
                    + 1
                )

        if self.text_enabled:
            self._log_handle = self.log_path.open(
                "a" if self.resume else "x",
                encoding="utf-8",
            )
        return attempt

    def write_event(
        self,
        event: str,
        *,
        log_level: str = "INFO",
        raw_fields: str | None = None,
        **fields: Any,
    ) -> None:
        if self._log_handle is None:
            return
        if raw_fields is None:
            parts = []
            for key, value in fields.items():
                text = " ".join(str(value).split())
                if any(char.isspace() for char in text):
                    text = json.dumps(text, ensure_ascii=False)
                parts.append(f"{key}={text}")
            raw_fields = " ".join(parts)
        suffix = f" {raw_fields}" if raw_fields else ""
        self._log_handle.write(
            f"{utc_now_iso()} {log_level.upper()} event={event}{suffix}\n"
        )
        self._log_handle.flush()

    def write_status(self, payload: dict[str, Any]) -> None:
        if not self.status_enabled:
            return
        temp_path = self.status_path.with_name(
            f".{self.status_path.name}.{os.getpid()}.tmp"
        )
        try:
            write_json(temp_path, payload)
            os.replace(temp_path, self.status_path)
        finally:
            temp_path.unlink(missing_ok=True)

    def close(self) -> None:
        if self._log_handle is None:
            return
        self._log_handle.close()
        self._log_handle = None
