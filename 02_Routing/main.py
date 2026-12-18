"""Interactive terminal CLI for Workflow 2: Fitness Coaching Router."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared.display import print_panel, print_rule, prompt_numbered_choice  # noqa: E402
from shared.llm_client import create_cli_client  # noqa: E402

if __package__:
    from .workflow import run_routing_workflow  # noqa: E402
else:
    from workflow import run_routing_workflow  # noqa: E402

DEMO_QUERIES = [
    "How many hours of sleep and daily steps do I need for general fitness?",
    "How much protein and water should I take daily during a fat loss cut?",
    "Design a 4-day push pull split with progressive overload for hypertrophy.",
    "My lower back hurts with sharp pain after deadlifts, what should I do?",
]


ROUTING_MENU_OPTIONS = [
    ("General wellness (sleep & daily steps)", DEMO_QUERIES[0]),
    ("Nutrition & macros (protein & hydration for fat loss)", DEMO_QUERIES[1]),
    ("Workout programming (4-day push/pull hypertrophy split)", DEMO_QUERIES[2]),
    ("Injury & recovery (lower back sharp pain after deadlifts)", DEMO_QUERIES[3]),
]


def prompt_user_query() -> str:
    """Let the user choose a fitness question by number or enter a custom question."""
    return prompt_numbered_choice(
        "Select a Fitness Question to Route",
        ROUTING_MENU_OPTIONS,
        default_index=1,
        allow_custom=True,
        custom_prompt="Enter your custom fitness question: ",
    )


def print_result(index: int, result) -> None:
    gate_badge = " | [bold red]CONFIDENCE ESCALATED[/bold red]" if result.decision.escalated_by_confidence_gate else ""
    header = (
        f"[bold cyan]Fitness Query #{index}[/bold cyan]\n"
        f"[bold]Input:[/bold] {result.query}\n"
        f"[bold]Route:[/bold] category=[green]{result.decision.category}[/green] | "
        f"difficulty=[yellow]{result.decision.difficulty}[/yellow] | "
        f"confidence={result.decision.confidence:.2f}{gate_badge}\n"
        f"[bold]Reason:[/bold] {result.decision.reasoning}\n"
        f"[bold]Dispatch:[/bold] tier={result.selected_tier} ({result.selected_model}) -> {result.handler_name}"
    )
    print_panel(header, border_style="cyan")
    print_panel(result.response, title="Specialized Fitness Coach Response", border_style="green")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Fitness Routing workflow.")
    parser.add_argument("--demo", action="store_true", help="Run built-in fitness demo queries.")
    parser.add_argument("--query", type=str, help="Route a single fitness question.")
    parser.add_argument("--mock", action="store_true", help="Use offline mock mode instead of a live API key.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON.")
    args = parser.parse_args()

    client = create_cli_client(use_mock=args.mock)
    provider_tag = f"{client.provider_name.upper()} LIVE" if client.mode == "live" else "MOCK"

    if args.query:
        res = run_routing_workflow(args.query, client=client)
        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print_rule(f"[bold]Workflow 2: Fitness Routing ({provider_tag} mode)")
            print_result(1, res)
        return

    if args.demo:
        results = [run_routing_workflow(q, client=client) for q in DEMO_QUERIES]
        if args.json:
            print(json.dumps([r.to_dict() for r in results], indent=2))
        else:
            print_rule(f"[bold]Workflow 2: Fitness Routing Demo ({provider_tag} mode)")
            for idx, res in enumerate(results, start=1):
                print_result(idx, res)
        return

    print_rule(f"[bold]Workflow 2: Fitness Routing Interactive ({provider_tag} mode)")
    counter = 1
    while True:
        user_query = prompt_user_query()
        print_result(counter, run_routing_workflow(user_query, client=client))
        counter += 1
        again = input("\nAsk another question? (1 = Yes, 0 = Exit) [0]: ").strip()
        if again != "1":
            break


if __name__ == "__main__":
    main()
