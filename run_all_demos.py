"""Run non-interactive terminal demos for all three fitness LLM workflows."""

from __future__ import annotations

import importlib

from shared.display import print_rule
from shared.llm_client import LLMClient


def main() -> None:
    client = LLMClient()
    print_rule(f"[bold blue]Fitness LLM Workflows Demo ({client.mode.upper()} mode)")

    chaining_main = importlib.import_module("01_Prompt_Chaining.main")
    chaining_wf = importlib.import_module("01_Prompt_Chaining.workflow")
    print_rule("[bold]1) Workflow: Prompt Chaining (Fitness Blueprint -> Gate -> Schedule -> Nutrition)")
    chaining_res = chaining_wf.run_prompt_chaining_workflow(chaining_main.DEMO_PROFILE, client=client)
    chaining_main.print_result(chaining_res)

    routing_main = importlib.import_module("02_Routing.main")
    routing_wf = importlib.import_module("02_Routing.workflow")
    print_rule("[bold]2) Workflow: Routing (Fitness Triage & Specialized Coaches)")
    for idx, query in enumerate(routing_main.DEMO_QUERIES, start=1):
        routing_main.print_result(idx, routing_wf.run_routing_workflow(query, client=client))

    eval_opt_main = importlib.import_module("03_Evaluator_Optimizer.main")
    eval_opt_wf = importlib.import_module("03_Evaluator_Optimizer.workflow")
    print_rule("[bold]3) Workflow: Evaluator-Optimizer (Workout Plan <-> Critic Loop)")
    opt_res = eval_opt_wf.run_evaluator_optimizer_workflow(
        eval_opt_main.DEFAULT_DEMO_TASK,
        max_iterations=4,
        target_score=8,
        client=client,
    )
    eval_opt_main.print_result(opt_res)


if __name__ == "__main__":
    main()
