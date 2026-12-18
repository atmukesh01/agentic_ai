"""Interactive terminal menu for the Fitness LLM Workflows project."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmark import main as run_benchmark_cli  # noqa: E402
from shared.display import print_panel, print_text  # noqa: E402
from shared.llm_client import LLMClient  # noqa: E402

chaining_main = importlib.import_module("01_Prompt_Chaining.main")
chaining_wf = importlib.import_module("01_Prompt_Chaining.workflow")
routing_main = importlib.import_module("02_Routing.main")
routing_wf = importlib.import_module("02_Routing.workflow")
eval_opt_main = importlib.import_module("03_Evaluator_Optimizer.main")
eval_opt_wf = importlib.import_module("03_Evaluator_Optimizer.workflow")
demos_runner = importlib.import_module("run_all_demos")


def main() -> None:
    client = LLMClient()
    while True:
        print_panel(
            "[bold cyan]Fitness AI Coaching & Planning — LLM Workflows Studio[/bold cyan]\n"
            f"Active Mode: [bold]{client.mode.upper()}[/bold]\n\n"
            "  [bold]1.[/bold] Workflow 1: Prompt Chaining (Goal -> Gate -> Workout Split -> Nutrition)\n"
            "  [bold]2.[/bold] Workflow 2: Routing (Classify Fitness Query -> Specialized Coach)\n"
            "  [bold]3.[/bold] Workflow 3: Evaluator-Optimizer (Workout Plan <-> Critic Rubric Loop)\n"
            "  [bold]4.[/bold] Run Empirical Benchmark Suite (Accuracy, Gate Rate, Score Gain)\n"
            "  [bold]5.[/bold] Run Non-Interactive Demo of All 3 Workflows\n"
            "  [bold]0.[/bold] Exit",
            title="Terminal Menu",
            border_style="blue",
        )
        choice = input("Select an option [1-5, 0 to exit]: ").strip()

        if choice == "1":
            profile = chaining_main.prompt_user_profile()
            res = chaining_wf.run_prompt_chaining_workflow(profile, client=client)
            chaining_main.print_result(res)
        elif choice == "2":
            query = routing_main.prompt_user_query()
            if query:
                res = routing_wf.run_routing_workflow(query, client=client)
                routing_main.print_result(1, res)
        elif choice == "3":
            task, target_score, max_iter = eval_opt_main.prompt_user_inputs()
            res = eval_opt_wf.run_evaluator_optimizer_workflow(
                task,
                max_iterations=max_iter,
                target_score=target_score,
                client=client,
            )
            eval_opt_main.print_result(res)
        elif choice == "4":
            run_benchmark_cli()
        elif choice == "5":
            demos_runner.main()
        elif choice == "0":
            print_text("[green]Goodbye! Stay consistent with your training.[/green]")
            break
        else:
            print_text("[yellow]Invalid choice. Please enter 0, 1, 2, 3, 4, or 5.[/yellow]")


if __name__ == "__main__":
    main()
