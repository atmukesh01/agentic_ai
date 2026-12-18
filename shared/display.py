"""Terminal rendering helpers with Rich styling when available and clean stdlib fallback."""

from __future__ import annotations

import importlib
import re
from typing import Sequence

from shared.telemetry import ExecutionTrace

try:
    _rich_console_mod = importlib.import_module("rich.console")
    _rich_panel_mod = importlib.import_module("rich.panel")
    _rich_table_mod = importlib.import_module("rich.table")
    _console = _rich_console_mod.Console()
    _Panel = _rich_panel_mod.Panel
    _Table = _rich_table_mod.Table
    HAS_RICH = True
except Exception:
    _console = None
    _Panel = None
    _Table = None
    HAS_RICH = False

_RICH_TAG_RE = re.compile(r"\[/?[a-zA-Z0-9_ #]+\]")


def _strip_markup(text: str) -> str:
    return _RICH_TAG_RE.sub("", text)


def print_text(text: str) -> None:
    """Print text using Rich markup if available, otherwise plain stripped text."""
    if HAS_RICH and _console is not None:
        _console.print(text)
    else:
        print(_strip_markup(text))


def print_rule(title: str) -> None:
    """Print a section divider rule."""
    if HAS_RICH and _console is not None:
        _console.rule(title)
    else:
        clean = _strip_markup(title)
        print(f"\n{'=' * 12} {clean} {'=' * 12}")


def print_panel(body: str, *, title: str = "", border_style: str = "cyan") -> None:
    """Render a bordered panel in the terminal."""
    if HAS_RICH and _console is not None and _Panel is not None:
        _console.print(_Panel(body, title=title or None, border_style=border_style))
    else:
        header = f"--- {title} ---" if title else "-" * 50
        print(f"\n{header}\n{_strip_markup(body)}\n{'-' * len(header)}")


def print_table(
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    right_align_cols: set[int] | None = None,
) -> None:
    """Render a structured table in the terminal."""
    right_cols = right_align_cols or set()
    if HAS_RICH and _console is not None and _Table is not None:
        table = _Table(title=title)
        for idx, header in enumerate(headers):
            justify = "right" if idx in right_cols else "left"
            table.add_column(header, justify=justify)
        for row in rows:
            table.add_row(*[str(cell) for cell in row])
        _console.print(table)
        return

    clean_rows = [[_strip_markup(str(c)) for c in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in clean_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(vals: Sequence[str]) -> str:
        parts = []
        for i, val in enumerate(vals):
            parts.append(val.rjust(widths[i]) if i in right_cols else val.ljust(widths[i]))
        return " | ".join(parts)

    print(f"\n{title}")
    print(fmt_row(headers))
    print("-+-".join("-" * w for w in widths))
    for row in clean_rows:
        print(fmt_row(row))


def print_trace_table(trace: ExecutionTrace) -> None:
    """Render an ExecutionTrace as a formatted table with token and cost summary."""
    rows = [
        [
            str(step.step_index),
            step.role,
            step.model,
            step.tier,
            f"{step.latency_ms:.2f}",
            str(step.prompt_tokens + step.completion_tokens),
            f"{step.estimated_cost_usd:.6f}",
            step.status,
        ]
        for step in trace.steps
    ]
    print_table(
        f"Execution Trace [{trace.trace_id}] — {trace.workflow_name}",
        ["#", "Role", "Model", "Tier", "Latency (ms)", "Tokens", "Est. Cost ($)", "Status"],
        rows,
        right_align_cols={0, 4, 5, 6},
    )
    print_panel(
        f"[bold]Wall Latency:[/bold] {trace.wall_latency_ms:.2f} ms  |  "
        f"[bold]Sum LLM Latency:[/bold] {trace.total_llm_latency_ms:.2f} ms  |  "
        f"[bold]Total Tokens:[/bold] {trace.total_tokens}  |  "
        f"[bold]Est. Cost:[/bold] ${trace.total_cost_usd:.6f}",
        border_style="blue",
    )


def prompt_numbered_choice(
    heading: str,
    options: Sequence[tuple[str, str]],
    *,
    default_index: int = 1,
    allow_custom: bool = False,
    custom_prompt: str = "Enter your custom input: ",
) -> str:
    """Display a numbered menu and return the chosen value (supports numbers, text, or Enter default)."""
    print_text(f"\n[bold cyan]{heading}[/bold cyan]")
    for idx, (label, _) in enumerate(options, start=1):
        print_text(f"  {idx}. {label}")
    if allow_custom:
        custom_idx = len(options) + 1
        print_text(f"  {custom_idx}. Enter custom text")
        max_idx = custom_idx
    else:
        max_idx = len(options)

    while True:
        raw = input(f"Select choice [1-{max_idx}, default {default_index}]: ").strip()
        if not raw:
            return options[default_index - 1][1]

        if raw.isdigit():
            num = int(raw)
            if 1 <= num <= len(options):
                return options[num - 1][1]
            if allow_custom and num == len(options) + 1:
                custom_val = input(custom_prompt).strip()
                if custom_val:
                    return custom_val
                print_text("[yellow]Custom input cannot be empty.[/yellow]")
                continue
            print_text(f"[yellow]Please enter a number between 1 and {max_idx}.[/yellow]")
            continue

        # Also accept direct label/value match if the user types words
        lowered = raw.lower()
        for label, value in options:
            if lowered in {label.lower(), value.lower()}:
                return value
        if allow_custom:
            return raw
        print_text(f"[yellow]Invalid input. Enter a number between 1 and {max_idx}.[/yellow]")

