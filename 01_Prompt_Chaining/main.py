"""Interactive terminal CLI for Workflow 1: Fitness Prompt Chaining."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared.display import print_panel, print_rule, print_text, prompt_numbered_choice  # noqa: E402
from shared.llm_client import create_cli_client  # noqa: E402

if __package__:
    from .workflow import FitnessProfile, run_prompt_chaining_workflow  # noqa: E402
else:
    from workflow import FitnessProfile, run_prompt_chaining_workflow  # noqa: E402

DEMO_PROFILE = FitnessProfile(
    goal="Muscle gain",
    weight_kg=68.0,
    experience_level="beginner",
    gender="male",
)


GOAL_OPTIONS = [
    ("Fat loss", "fat loss"),
    ("Muscle gain", "muscle gain"),
    ("Endurance / Stamina", "endurance"),
    ("General fitness", "general fitness"),
]

LEVEL_OPTIONS = [
    ("Beginner", "beginner"),
    ("Intermediate", "intermediate"),
    ("Advanced", "advanced"),
]

GENDER_OPTIONS = [
    ("Male", "male"),
    ("Female", "female"),
    ("Other", "other"),
]


def prompt_user_profile() -> FitnessProfile:
    """Ask the user ONLY for primary fitness goal, weight (kg), experience level, and gender using numbered choices."""
    goal = prompt_numbered_choice("1. Primary Fitness Goal", GOAL_OPTIONS, default_index=2)

    print_text("\n[bold cyan]2. Body Weight (kg)[/bold cyan]")
    while True:
        raw_weight = input("Enter weight in kg (e.g. 68) [70]: ").strip() or "70"
        try:
            weight_kg = float(raw_weight)
            if 35.0 <= weight_kg <= 250.0:
                break
            print_text("[yellow]Please enter a realistic weight between 35 and 250 kg.[/yellow]")
        except ValueError:
            print_text("[yellow]Please enter a valid numeric weight in kg.[/yellow]")

    level = prompt_numbered_choice("3. Experience Level", LEVEL_OPTIONS, default_index=1)
    gender = prompt_numbered_choice("4. Gender", GENDER_OPTIONS, default_index=1)

    return FitnessProfile(
        goal=goal,
        weight_kg=weight_kg,
        experience_level=level,
        gender=gender,
    )


def print_result(result) -> None:
    p = result.profile
    bp = result.blueprint
    gate = result.gate_check
    adj_text = "; ".join(gate.adjustments) if gate.adjustments else "None"

    print_panel(
        f"[bold]Inputs:[/bold] Goal={p.goal} | Weight={p.weight_kg:.1f} kg | "
        f"Level={p.experience_level} | Gender={p.gender}\n"
        f"[bold]Chain Flow:[/bold] Profile -> [LLM 1: Targets] -> [Safety Gate] -> "
        "[LLM 2: Workout Split] -> [LLM 3: Meal & Recovery]",
        title="Agentic Prompt Chaining Pipeline",
        border_style="blue",
    )
    print_panel(
        f"[bold]Split:[/bold] {bp.split_name} ({bp.recommended_days_per_week} train / {bp.rest_days} rest)\n"
        f"[bold]Calories:[/bold] {bp.target_calories} kcal/day (Est. TDEE ~{bp.estimated_tdee_kcal} kcal)\n"
        f"[bold]Macros:[/bold] Protein {bp.daily_protein_g}g | Carbs {bp.daily_carbs_g}g | Fats {bp.daily_fats_g}g | Water {bp.hydration_liters}L\n"
        f"[bold]Rationale:[/bold] {bp.rationale}\n"
        f"[bold]Programmatic Gate:[/bold] passed={gate.passed} | {gate.notes} | Adjustments: {adj_text}",
        title="Step 1 + Programmatic Gate: Validated Physiological Targets",
        border_style="cyan",
    )
    print_panel(result.workout_schedule, title="Step 2 (Chained from Step 1): Weekly Workout Program", border_style="green")
    print_panel(result.nutrition_recovery_plan, title="Step 3 (Chained from Step 2): Meal & Recovery Plan", border_style="magenta")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Fitness Prompt Chaining workflow.")
    parser.add_argument("--demo", action="store_true", help="Run built-in fitness demo without prompts.")
    parser.add_argument("--mock", action="store_true", help="Use offline mock mode instead of a live API key.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON.")
    args = parser.parse_args()

    client = create_cli_client(use_mock=args.mock)
    profile = DEMO_PROFILE if args.demo else prompt_user_profile()
    result = run_prompt_chaining_workflow(profile, client=client)

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        provider_tag = f"{client.provider_name.upper()} LIVE" if client.mode == "live" else "MOCK"
        print_rule(f"[bold]Workflow 1: Fitness Prompt Chaining ({provider_tag} mode)")
        print_result(result)


if __name__ == "__main__":
    main()
