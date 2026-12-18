"""Unified LLM client supporting live OpenAI-compatible APIs, mock execution, and telemetry."""

from __future__ import annotations

import importlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from shared.telemetry import StepTelemetry, estimate_cost_usd, estimate_tokens


def load_dotenv_file(env_path: Path | None = None) -> None:
    """Load key=value pairs from a .env file into os.environ if not already set."""
    target = env_path or Path(__file__).resolve().parent.parent / ".env"
    if not target.is_file():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class LLMResponse:
    """Structured response returned by an LLM call, including token and cost telemetry."""

    content: str
    model: str
    tier: str
    mode: str
    role: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float

    def to_step_telemetry(self, step_index: int, status: str = "ok", note: str = "") -> StepTelemetry:
        """Convert this LLM response into a StepTelemetry record."""
        return StepTelemetry(
            step_index=step_index,
            role=self.role,
            model=self.model,
            tier=self.tier,
            mode=self.mode,
            latency_ms=self.latency_ms,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            estimated_cost_usd=self.estimated_cost_usd,
            status=status,
            note=note,
        )


class LLMClient:
    """Client that routes LLM calls to a live OpenAI-compatible endpoint or a mock handler."""

    DEFAULT_MODELS = {
        "fast": "gpt-4o-mini",
        "standard": "gpt-4o-mini",
        "smart": "gpt-4o",
    }

    def __init__(self, mode: str = "auto", simulated_delay_ms: float = 0.0) -> None:
        load_dotenv_file()
        self.api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        self.base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or None
        self.simulated_delay_ms = max(0.0, simulated_delay_ms)

        if mode == "auto":
            self.mode = "live" if self.api_key else "mock"
        elif mode in {"live", "mock"}:
            self.mode = mode
        else:
            raise ValueError(f"Unsupported LLMClient mode: {mode}")

        if self.mode == "live" and not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required when running in 'live' mode.")

        self._openai_client: Any = None
        if self.mode == "live":
            openai_mod = importlib.import_module("openai")
            self._openai_client = openai_mod.OpenAI(api_key=self.api_key, base_url=self.base_url)

    def resolve_model(self, tier: str) -> str:
        """Resolve the model name for the given capability tier."""
        env_overrides = {
            "fast": os.environ.get("LLM_MODEL_FAST"),
            "standard": os.environ.get("LLM_MODEL_STANDARD"),
            "smart": os.environ.get("LLM_MODEL_SMART"),
        }
        override = env_overrides.get(tier)
        if override:
            return override.strip()
        base = self.DEFAULT_MODELS.get(tier, self.DEFAULT_MODELS["standard"])
        return base if self.mode == "live" else f"mock-{base}"

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        tier: str = "standard",
        role: str = "assistant",
        temperature: float = 0.2,
        mock_handler: Callable[[str], str] | None = None,
    ) -> LLMResponse:
        """Execute a chat completion and return an LLMResponse with telemetry metadata."""
        start = time.perf_counter()
        model = self.resolve_model(tier)

        if self.mode == "live":
            completion = self._openai_client.chat.completions.create(
                model=model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = (completion.choices[0].message.content or "").strip()
            usage = getattr(completion, "usage", None)
            prompt_tokens = (
                int(getattr(usage, "prompt_tokens", 0))
                if usage and getattr(usage, "prompt_tokens", None) is not None
                else estimate_tokens(system_prompt + "\n" + user_prompt)
            )
            completion_tokens = (
                int(getattr(usage, "completion_tokens", 0))
                if usage and getattr(usage, "completion_tokens", None) is not None
                else estimate_tokens(content)
            )
        else:
            if self.simulated_delay_ms > 0:
                time.sleep(self.simulated_delay_ms / 1000.0)
            if mock_handler is not None:
                content = mock_handler(user_prompt)
            else:
                content = f"[Mock {role}] Processed input ({len(user_prompt)} chars)."
            prompt_tokens = estimate_tokens(system_prompt + "\n" + user_prompt)
            completion_tokens = estimate_tokens(content)

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        cost = estimate_cost_usd(model, prompt_tokens, completion_tokens)
        return LLMResponse(
            content=content,
            model=model,
            tier=tier,
            mode=self.mode,
            role=role,
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=cost,
        )


def extract_json(text: str) -> dict[str, Any]:
    """Parse JSON from raw model output, stripping optional markdown code fences."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned)
