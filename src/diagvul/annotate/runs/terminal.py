from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, TextIO

from rich.console import Console, Group
from rich.live import Live
from rich.text import Text

from diagvul.annotate.config import ObservabilityTerminalConfig
from diagvul.annotate.runs.logging import utc_now_iso


@dataclass(frozen=True)
class ProgressSnapshot:
    run_id: str
    completed: int
    total_samples: int
    current_shard_number: int
    total_shards: int
    current_shard_completed: int
    current_shard_total: int
    work_unit_label: str
    active_samples: int
    outcomes: Mapping[str, int]
    model_calls: int
    total_tokens: int
    rate: float
    eta_seconds: float | None
    oldest_node: Mapping[str, object] | None
    static_bars: bool
    bar_width: int


def static_progress_bar(completed: int, total: int, width: int) -> str:
    if total <= 0:
        return "░" * width
    filled = min(width, max(0, round(width * completed / total)))
    return "█" * filled + "░" * (width - filled)


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "--"
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _format_tokens(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return str(value)


def progress_line(snapshot: ProgressSnapshot) -> str:
    overall_bar = ""
    shard_bar = ""
    if snapshot.static_bars:
        overall_bar = (
            "["
            + static_progress_bar(
                snapshot.completed,
                snapshot.total_samples,
                snapshot.bar_width,
            )
            + "] "
        )
        shard_bar = (
            "["
            + static_progress_bar(
                snapshot.current_shard_completed,
                snapshot.current_shard_total,
                snapshot.bar_width,
            )
            + "] "
        )
    percent = (
        100 * snapshot.completed / snapshot.total_samples
        if snapshot.total_samples
        else 0
    )
    return (
        f"overall={overall_bar}{snapshot.completed}/{snapshot.total_samples} "
        f"{percent:.2f}% "
        f"{snapshot.work_unit_label} "
        f"{shard_bar}{snapshot.current_shard_completed}/{snapshot.current_shard_total} "
        f"active={snapshot.active_samples} rate={snapshot.rate:.3f}/s "
        f"eta={_format_duration(snapshot.eta_seconds)} "
        f"outcomes=A:{snapshot.outcomes['accepted']},"
        f"R:{snapshot.outcomes['rejected']},"
        f"V:{snapshot.outcomes['review']},"
        f"Ex:{snapshot.outcomes['excluded']},"
        f"Error:{snapshot.outcomes['error']} "
        f"calls={snapshot.model_calls} tokens={_format_tokens(snapshot.total_tokens)}"
    )


def render_terminal(snapshot: ProgressSnapshot) -> Group:
    overall_bar = static_progress_bar(
        snapshot.completed,
        snapshot.total_samples,
        snapshot.bar_width,
    )
    shard_bar = static_progress_bar(
        snapshot.current_shard_completed,
        snapshot.current_shard_total,
        snapshot.bar_width,
    )
    oldest_text = "--"
    if snapshot.oldest_node is not None:
        oldest_text = (
            f"{snapshot.oldest_node['node']}/{snapshot.oldest_node['sample_id']} "
            f"{float(snapshot.oldest_node['elapsed_seconds']):.0f}s"
        )
    percent = (
        100 * snapshot.completed / snapshot.total_samples
        if snapshot.total_samples
        else 0
    )
    return Group(
        Text(f"DiagVul annotate · {snapshot.run_id}", style="bold cyan"),
        Text(
            f"Overall   {overall_bar}  {snapshot.completed}/{snapshot.total_samples}  "
            f"{percent:.1f}%  {snapshot.rate:.2f}/s  "
            f"ETA {_format_duration(snapshot.eta_seconds)}"
        ),
        Text(
            f"{snapshot.work_unit_label.replace('=', ' ').title()} "
            f"{shard_bar}  {snapshot.current_shard_completed}/"
            f"{snapshot.current_shard_total}"
        ),
        Text(
            f"A/R/V/Ex + Error  A {snapshot.outcomes['accepted']}  "
            f"R {snapshot.outcomes['rejected']}  "
            f"V {snapshot.outcomes['review']}  "
            f"Ex {snapshot.outcomes['excluded']}  "
            f"Error {snapshot.outcomes['error']}  "
            f"Active {snapshot.active_samples}"
        ),
        Text(
            f"Calls {snapshot.model_calls:,}  "
            f"Tokens {_format_tokens(snapshot.total_tokens)}  Oldest {oldest_text}"
        ),
    )


class AnnotationTerminal:
    """Own terminal-mode selection and Rich/plain rendering."""

    def __init__(
        self,
        *,
        config: ObservabilityTerminalConfig,
        stream: TextIO,
        enabled: bool,
    ) -> None:
        self.config = config
        self.stream = stream
        self.enabled = enabled
        self.plain = False
        self._rich_live: Live | None = None

    def start(self, snapshot: ProgressSnapshot) -> None:
        if not self.enabled:
            return
        is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        use_rich = self.config.mode == "rich" or (
            self.config.mode == "auto" and is_tty
        )
        if not use_rich:
            self.plain = True
            print(
                f"{utc_now_iso()} INFO event=run_started run_id={snapshot.run_id} "
                f"total={snapshot.total_samples}",
                file=self.stream,
                flush=True,
            )
            return
        console = Console(
            file=self.stream,
            force_terminal=True,
            color_system="auto",
        )
        self._rich_live = Live(
            render_terminal(snapshot),
            console=console,
            refresh_per_second=self.config.refresh_per_second,
            transient=False,
        )
        self._rich_live.start(refresh=True)

    def refresh(self, snapshot: ProgressSnapshot, *, force: bool = False) -> None:
        if self._rich_live is not None:
            self._rich_live.update(render_terminal(snapshot), refresh=force)

    def write_plain_progress(self, line: str) -> None:
        if self.plain:
            print(
                f"{utc_now_iso()} INFO event=progress {line}",
                file=self.stream,
                flush=True,
            )

    def stop(self, snapshot: ProgressSnapshot) -> None:
        if self._rich_live is None:
            return
        self.refresh(snapshot, force=True)
        self._rich_live.stop()
        self._rich_live = None
