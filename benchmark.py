"""Empirical benchmark and evaluation suite for the three fitness LLM workflows."""

from __future__ import annotations

import argparse
import importlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from shared.display import print_table, print_text
from shared.llm_client import LLMClient, create_cli_client

chaining_wf = importlib.import_module("01_Prompt_Chaining.workflow")
routing_wf = importlib.import_module("02_Routing.workflow")
eval_opt_wf = importlib.import_module("03_Evaluator_Optimizer.workflow")

CHAINING_DATASET = [
    chaining_wf.FitnessProfile("fat loss", 72.0, "beginner", "female"),
    chaining_wf.FitnessProfile("muscle gain", 75.0, "intermediate", "male"),
    chaining_wf.FitnessProfile("5k endurance", 64.0, "beginner", "other"),
    chaining_wf.FitnessProfile("strength gain", 85.0, "advanced", "male"),
]

ROUTING_DATASET = [
    ("How many daily steps and hours of sleep support general wellness?", "general_wellness"),
    ("What is a healthy baseline weekly activity habit for beginners?", "general_wellness"),
    ("How much protein and water should I consume daily to build muscle?", "nutrition_macros"),
    ("What calorie intake works for a lean fat loss cut?", "nutrition_macros"),
    ("Design a 4-day push pull workout split using progressive overload.", "workout_training"),
    ("How many sets and reps should I do for bench press and squats?", "workout_training"),
    ("My lower back hurts with sharp pain after deadlifts, what should I do?", "injury_recovery"),
    ("I have knee soreness and shoulder strain, should I take a deload?", "injury_recovery"),
]

EVAL_OPT_TASKS = [
    "30-minute dumbbell full-body workout for a busy college student",
    "Home bodyweight strength and core routine for beginners",
    "3-day upper-body and lower-body hypertrophy split with dumbbells",
]


@dataclass(frozen=True)
class BenchmarkSummary:
    """Aggregated evaluation metrics across all three fitness workflows."""

    mode: str
    chaining_pass_rate: float
    chaining_cases: int
    chaining_avg_cost_usd: float
    routing_accuracy: float
    routing_cases: int
    routing_avg_cost_usd: float
    eval_opt_acceptance_rate: float
    eval_opt_avg_iterations: float
    eval_opt_avg_score_delta: float
    total_tokens_evaluated: int
    total_estimated_cost_usd: float

    def to_dict(self) -> dict:
        return asdict(self)


def run_benchmark(client: LLMClient | None = None, save_reports: bool = True) -> BenchmarkSummary:
    """Execute labeled benchmarks for Prompt Chaining, Routing, and Evaluator-Optimizer."""
    active_client = client or LLMClient(mode="live")
    total_tokens = 0
    total_cost = 0.0

    # 1. Prompt Chaining gate compliance & cost
    chaining_passed = 0
    chaining_costs: list[float] = []
    for profile in CHAINING_DATASET:
        res = chaining_wf.run_prompt_chaining_workflow(profile, client=active_client)
        beginner_safe = not (profile.experience_level == "beginner" and res.blueprint.recommended_days_per_week > 4)
        if res.gate_check.passed and beginner_safe and res.workout_schedule and res.nutrition_recovery_plan:
            chaining_passed += 1
        chaining_costs.append(res.trace.total_cost_usd)
        total_tokens += res.trace.total_tokens
        total_cost += res.trace.total_cost_usd

    # 2. Routing classification accuracy & cost
    routing_correct = 0
    routing_costs: list[float] = []
    for query, expected_cat in ROUTING_DATASET:
        res = routing_wf.run_routing_workflow(query, client=active_client)
        if res.decision.category == expected_cat:
            routing_correct += 1
        routing_costs.append(res.trace.total_cost_usd)
        total_tokens += res.trace.total_tokens
        total_cost += res.trace.total_cost_usd

    # 3. Evaluator-Optimizer convergence & score improvement
    accepted_count = 0
    iterations_list: list[int] = []
    deltas: list[int] = []
    for task in EVAL_OPT_TASKS:
        res = eval_opt_wf.run_evaluator_optimizer_workflow(task, max_iterations=4, target_score=8, client=active_client)
        if res.accepted:
            accepted_count += 1
        iterations_list.append(res.iterations_used)
        deltas.append(res.score_delta)
        total_tokens += res.trace.total_tokens
        total_cost += res.trace.total_cost_usd

    summary = BenchmarkSummary(
        mode=active_client.mode,
        chaining_pass_rate=round(chaining_passed / len(CHAINING_DATASET), 4),
        chaining_cases=len(CHAINING_DATASET),
        chaining_avg_cost_usd=round(sum(chaining_costs) / len(chaining_costs), 6),
        routing_accuracy=round(routing_correct / len(ROUTING_DATASET), 4),
        routing_cases=len(ROUTING_DATASET),
        routing_avg_cost_usd=round(sum(routing_costs) / len(routing_costs), 6),
        eval_opt_acceptance_rate=round(accepted_count / len(EVAL_OPT_TASKS), 4),
        eval_opt_avg_iterations=round(sum(iterations_list) / len(iterations_list), 2),
        eval_opt_avg_score_delta=round(sum(deltas) / len(deltas), 2),
        total_tokens_evaluated=total_tokens,
        total_estimated_cost_usd=round(total_cost, 6),
    )

    if save_reports:
        reports_dir = Path(__file__).resolve().parent / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "benchmark_summary.json").write_text(
            json.dumps(summary.to_dict(), indent=2),
            encoding="utf-8",
        )
        md_lines = [
            "# Empirical Fitness Workflow Benchmark Report",
            "",
            f"- **Execution Mode:** `{summary.mode.upper()}`",
            f"- **Total Tokens Evaluated:** `{summary.total_tokens_evaluated}`",
            f"- **Total Estimated Cost (USD):** `${summary.total_estimated_cost_usd:.6f}`",
            "",
            "| Workflow | Primary Metric | Value | Cost / Convergence Highlight |",
            "| :--- | :--- | :--- | :--- |",
            f"| Prompt Chaining (`01_Prompt_Chaining`) | Safety Gate & Plan Pass Rate | {summary.chaining_pass_rate * 100:.1f}% ({summary.chaining_cases} profiles) | Avg Cost: `${summary.chaining_avg_cost_usd:.6f}`/plan |",
            f"| Routing (`02_Routing`) | Triage Classification Accuracy | {summary.routing_accuracy * 100:.1f}% ({summary.routing_cases} queries) | Avg Cost: `${summary.routing_avg_cost_usd:.6f}`/query |",
            f"| Evaluator-Optimizer (`03_Evaluator_Optimizer`) | Rubric Acceptance Rate | {summary.eval_opt_acceptance_rate * 100:.1f}% | Avg Iterations: `{summary.eval_opt_avg_iterations}`, Avg Gain: `+{summary.eval_opt_avg_score_delta}` pts |",
        ]
        (reports_dir / "benchmark_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return summary


def print_summary(summary: BenchmarkSummary) -> None:
    rows = [
        [
            "01_Prompt_Chaining",
            f"Gate & Plan Pass ({summary.chaining_cases} cases)",
            f"{summary.chaining_pass_rate * 100:.1f}%",
            f"Avg ${summary.chaining_avg_cost_usd:.6f} / plan",
        ],
        [
            "02_Routing",
            f"Triage Accuracy ({summary.routing_cases} cases)",
            f"{summary.routing_accuracy * 100:.1f}%",
            f"Avg ${summary.routing_avg_cost_usd:.6f} / query",
        ],
        [
            "03_Evaluator_Optimizer",
            "Rubric Acceptance Rate",
            f"{summary.eval_opt_acceptance_rate * 100:.1f}%",
            f"{summary.eval_opt_avg_iterations} iters, +{summary.eval_opt_avg_score_delta} pts",
        ],
    ]
    print_table(
        f"Fitness LLM Workflow Benchmark Summary ({summary.mode.upper()} mode)",
        ["Workflow", "Metric", "Result", "Efficiency / Cost"],
        rows,
    )
    print_text(
        f"[dim]Total Tokens: {summary.total_tokens_evaluated} | "
        f"Est. Cost: ${summary.total_estimated_cost_usd:.6f} | "
        f"Saved to reports/benchmark_summary.json & reports/benchmark_report.md[/dim]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run empirical benchmark across all 3 fitness workflows.")
    parser.add_argument("--mock", action="store_true", help="Use offline mock mode instead of a live API key.")
    args = parser.parse_args()

    client = create_cli_client(use_mock=args.mock)
    summary = run_benchmark(client=client, save_reports=True)
    print_summary(summary)


if __name__ == "__main__":
    main()
