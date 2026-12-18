"""Interactive terminal CLI for Workflow 3: Fitness Evaluator-Optimizer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared.display import print_panel, print_rule, print_table, print_text, prompt_numbered_choice  # noqa: E402
from shared.llm_client import create_cli_client  # noqa: E402

if __package__:
    from .workflow import run_evaluator_optimizer_workflow  # noqa: E402
else:
    from workflow import run_evaluator_optimizer_workflow  # noqa: E402

DEFAULT_DEMO_TASK = "30-minute dumbbell full-body workout for a busy college student"


WORKOUT_TASK_OPTIONS = [
    ("30-minute dumbbell full-body workout (busy college student)", DEFAULT_DEMO_TASK),
    ("Home bodyweight fat-loss & core circuit for beginners", "Home bodyweight fat-loss and core circuit for beginners"),
    ("4-day upper/lower hypertrophy workout split", "4-day upper/lower hypertrophy workout split"),
]


def prompt_user_inputs() -> tuple[str, int, int]:
    """Ask the user in the terminal for workout request, target score, and max iterations."""
    task = prompt_numbered_choice(
        "1. Select Workout Optimization Request",
        WORKOUT_TASK_OPTIONS,
        default_index=1,
        allow_custom=True,
        custom_prompt="Enter your custom workout request: ",
    )

    print_text("\n[bold cyan]2. Target Quality Score (1-10)[/bold cyan]")
    raw_target = input("Minimum target score 1-10 [8]: ").strip() or "8"
    try:
        target_score = max(1, min(10, int(raw_target)))
    except ValueError:
        target_score = 8

    print_text("\n[bold cyan]3. Max Refinement Iterations (1-8)[/bold cyan]")
    raw_max = input("Max iterations [4]: ").strip() or "4"
    try:
        max_iterations = max(1, min(8, int(raw_max)))
    except ValueError:
        max_iterations = 4

    return task, target_score, max_iterations


def print_result(result) -> None:
    print_panel(
        f"[bold]Fitness Request:[/bold] {result.task}\n[bold]Target Score:[/bold] {result.target_score}/10",
        border_style="cyan",
    )

    rows = []
    for rec in result.history:
        ev = rec.evaluation
        v_str = "[bold green]PASS[/bold green]" if ev.verdict == "PASS" else "[yellow]NEEDS_REVISION[/yellow]"
        rows.append(
            [
                str(rec.iteration),
                v_str,
                f"{ev.score}/10",
                str(ev.rubric.safety_warmup),
                str(ev.rubric.exercise_balance),
                str(ev.rubric.progressive_overload),
                str(ev.rubric.clarity_specificity),
                ev.feedback,
            ]
        )

    print_table(
        "Fitness Rubric Progression Across Iterations",
        ["Iter", "Verdict", "Overall", "Warmup/Safe", "Balance", "Overload", "Clarity", "Critic Feedback"],
        rows,
        right_align_cols={0, 2, 3, 4, 5, 6},
    )
    print_panel(
        f"[bold]Accepted:[/bold] {result.accepted}  |  "
        f"[bold]Iterations:[/bold] {result.iterations_used}  |  "
        f"[bold]Score Progression:[/bold] {' -> '.join(map(str, result.score_progression))} "
        f"(+{result.score_delta})\n\n{result.final_output}",
        title="Final Optimized Fitness Program",
        border_style="green" if result.accepted else "yellow",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Fitness Evaluator-Optimizer workflow.")
    parser.add_argument("--demo", action="store_true", help="Run built-in fitness demo without prompts.")
    parser.add_argument("--task", type=str, help="Custom workout plan request.")
    parser.add_argument("--max-iterations", type=int, default=4, help="Maximum refinement iterations.")
    parser.add_argument("--target-score", type=int, default=8, help="Minimum passing score (1-10).")
    parser.add_argument("--mock", action="store_true", help="Use offline mock mode instead of a live API key.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON.")
    args = parser.parse_args()

    client = create_cli_client(use_mock=args.mock)

    if args.task:
        task, target_score, max_iterations = args.task, args.target_score, args.max_iterations
    elif args.demo:
        task, target_score, max_iterations = DEFAULT_DEMO_TASK, args.target_score, args.max_iterations
    else:
        task, target_score, max_iterations = prompt_user_inputs()

    result = run_evaluator_optimizer_workflow(
        task,
        max_iterations=max_iterations,
        target_score=target_score,
        client=client,
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        provider_tag = f"{client.provider_name.upper()} LIVE" if client.mode == "live" else "MOCK"
        print_rule(f"[bold]Workflow 3: Fitness Evaluator-Optimizer ({provider_tag} mode)")
        print_result(result)


if __name__ == "__main__":
    main()
