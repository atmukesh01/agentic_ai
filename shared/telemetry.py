"""Execution telemetry, token/cost accounting, and trace export utilities."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

# Approximate per-1K token pricing (USD) for comparative cost estimation
MODEL_PRICING_PER_1K: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.00015, 0.00060),
    "gpt-4o": (0.00250, 0.01000),
    "gemini-2.5-flash": (0.00015, 0.00060),
    "gemini-2.5-pro": (0.00125, 0.00500),
    "llama-3.1-8b-instant": (0.00005, 0.00008),
    "llama-3.3-70b-versatile": (0.00059, 0.00079),
    "openai/gpt-4o-mini": (0.00015, 0.00060),
    "openai/gpt-4o": (0.00250, 0.01000),
}


def estimate_tokens(text: str) -> int:
    """Estimate token count using ~4 chars/token heuristic when usage metadata is absent."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost from model name and token counts."""
    normalized = model.removeprefix("mock-")
    in_rate, out_rate = MODEL_PRICING_PER_1K.get(normalized, (0.0005, 0.0015))
    cost = (prompt_tokens / 1000.0) * in_rate + (completion_tokens / 1000.0) * out_rate
    return round(cost, 6)


@dataclass(frozen=True)
class StepTelemetry:
    """Telemetry record for a single LLM call or programmatic gate."""

    step_index: int
    role: str
    model: str
    tier: str
    mode: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    status: str = "ok"
    note: str = ""


@dataclass
class ExecutionTrace:
    """Aggregated execution trace for an entire workflow run."""

    workflow_name: str
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    started_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    wall_latency_ms: float = 0.0
    steps: list[StepTelemetry] = field(default_factory=list)

    @property
    def total_llm_latency_ms(self) -> float:
        return round(sum(s.latency_ms for s in self.steps), 2)

    @property
    def total_prompt_tokens(self) -> int:
        return sum(s.prompt_tokens for s in self.steps)

    @property
    def total_completion_tokens(self) -> int:
        return sum(s.completion_tokens for s in self.steps)

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens

    @property
    def total_cost_usd(self) -> float:
        return round(sum(s.estimated_cost_usd for s in self.steps), 6)

    def add_step(self, step: StepTelemetry) -> None:
        self.steps.append(step)

    def to_dict(self) -> dict:
        return {
            "workflow_name": self.workflow_name,
            "trace_id": self.trace_id,
            "started_at_utc": self.started_at_utc,
            "wall_latency_ms": round(self.wall_latency_ms, 2),
            "total_llm_latency_ms": self.total_llm_latency_ms,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "steps": [asdict(s) for s in self.steps],
        }

    def save_json(self, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return output_path
