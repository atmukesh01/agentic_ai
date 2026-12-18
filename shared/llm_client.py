"""Unified LLM client supporting multi-provider live APIs (OpenAI, Gemini, Groq, OpenRouter) and mock testing."""

from __future__ import annotations

import getpass
import importlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from shared.telemetry import StepTelemetry, estimate_cost_usd, estimate_tokens

PROVIDER_SPECS: list[dict[str, Any]] = [
    {
        "name": "openai",
        "label": "OpenAI (OPENAI_API_KEY)",
        "env_var": "OPENAI_API_KEY",
        "base_url": None,
        "models": {"fast": "gpt-4o-mini", "standard": "gpt-4o-mini", "smart": "gpt-4o"},
    },
    {
        "name": "gemini",
        "label": "Google Gemini (GEMINI_API_KEY)",
        "env_var": "GEMINI_API_KEY",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "models": {"fast": "gemini-2.5-flash", "standard": "gemini-2.5-flash", "smart": "gemini-2.5-pro"},
    },
    {
        "name": "groq",
        "label": "Groq (GROQ_API_KEY)",
        "env_var": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "models": {
            "fast": "llama-3.1-8b-instant",
            "standard": "llama-3.3-70b-versatile",
            "smart": "llama-3.3-70b-versatile",
        },
    },
    {
        "name": "openrouter",
        "label": "OpenRouter (OPENROUTER_API_KEY)",
        "env_var": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "models": {"fast": "openai/gpt-4o-mini", "standard": "openai/gpt-4o-mini", "smart": "openai/gpt-4o"},
    },
]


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


def _save_env_key(env_var: str, api_key: str, env_path: Path | None = None) -> Path:
    """Persist an API key to the local gitignored .env file."""
    target = env_path or Path(__file__).resolve().parent.parent / ".env"
    lines: list[str] = []
    if target.is_file():
        lines = [
            ln for ln in target.read_text(encoding="utf-8").splitlines()
            if not ln.strip().startswith(f"{env_var}=")
        ]
    lines.append(f"{env_var}={api_key}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def detect_live_provider() -> dict[str, Any] | None:
    """Return the first configured live LLM provider from environment / .env."""
    load_dotenv_file()
    for spec in PROVIDER_SPECS:
        key = os.environ.get(spec["env_var"], "").strip()
        if key:
            base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or spec["base_url"]
            return {
                "name": spec["name"],
                "env_var": spec["env_var"],
                "api_key": key,
                "base_url": base_url,
                "models": spec["models"],
            }
    return None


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
    """Client that routes LLM calls to a live OpenAI-compatible provider or a mock handler."""

    DEFAULT_MODELS = {
        "fast": "gpt-4o-mini",
        "standard": "gpt-4o-mini",
        "smart": "gpt-4o",
    }

    def __init__(self, mode: str = "live", simulated_delay_ms: float = 0.0) -> None:
        provider = detect_live_provider()
        self.simulated_delay_ms = max(0.0, simulated_delay_ms)

        if mode == "auto":
            self.mode = "live" if provider else "mock"
        elif mode in {"live", "mock"}:
            self.mode = mode
        else:
            raise ValueError(f"Unsupported LLMClient mode: {mode}")

        if self.mode == "live" and not provider:
            raise RuntimeError(
                "No live LLM API key found. Set one of GEMINI_API_KEY, GROQ_API_KEY, "
                "OPENAI_API_KEY, or OPENROUTER_API_KEY in .env (or environment), or pass --mock."
            )

        self.provider_name = provider["name"] if (self.mode == "live" and provider) else "mock"
        self.api_key = provider["api_key"] if (self.mode == "live" and provider) else ""
        self.base_url = provider["base_url"] if (self.mode == "live" and provider) else None
        self.provider_models = (
            provider["models"] if (self.mode == "live" and provider) else self.DEFAULT_MODELS
        )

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
        base = self.provider_models.get(tier, self.provider_models["standard"])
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
            try:
                completion = self._openai_client.chat.completions.create(
                    model=model,
                    temperature=temperature,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Live LLM call failed ({self.provider_name}, model={model}, role={role}): {exc}"
                ) from exc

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


def create_cli_client(*, use_mock: bool = False) -> LLMClient:
    """Create an LLMClient for CLI execution, defaulting to LIVE mode with interactive key setup."""
    if use_mock:
        return LLMClient(mode="mock")

    if detect_live_provider():
        return LLMClient(mode="live")

    if not sys.stdin.isatty():
        raise RuntimeError(
            "Live API key required. Set GEMINI_API_KEY, GROQ_API_KEY, OPENAI_API_KEY, or "
            "OPENROUTER_API_KEY in .env (or pass --mock for offline testing)."
        )

    print("\nNo live API key found in .env or environment variables.")
    print("Choose your live LLM provider to connect:")
    for idx, spec in enumerate(PROVIDER_SPECS, start=1):
        print(f"  {idx}. {spec['label']}")

    while True:
        raw_choice = input(f"Select provider [1-{len(PROVIDER_SPECS)}, default 2 (Gemini)]: ").strip() or "2"
        if raw_choice.isdigit() and 1 <= int(raw_choice) <= len(PROVIDER_SPECS):
            chosen = PROVIDER_SPECS[int(raw_choice) - 1]
            break
        print(f"Please enter a number between 1 and {len(PROVIDER_SPECS)}.")

    api_key = getpass.getpass(f"Paste your {chosen['env_var']} (input hidden): ").strip()
    if not api_key:
        raise RuntimeError("API key cannot be empty when running in live mode.")

    os.environ[chosen["env_var"]] = api_key
    save_choice = input("Save this key to local .env for future runs? (1 = Yes, 0 = No) [1]: ").strip() or "1"
    if save_choice == "1":
        saved_path = _save_env_key(chosen["env_var"], api_key)
        print(f"Saved {chosen['env_var']} to {saved_path} (excluded from Git via .gitignore).")

    return LLMClient(mode="live")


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
