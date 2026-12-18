"""Prompt Chaining Workflow (Fitness Domain): strictly chained sequential LLM calls with programmatic gates.

Pipeline:
  User Profile (goal, weight_kg, experience_level, gender)
    -> [LLM Call 1] Physiological Assessment & Macro/Split Targets
    -> [Programmatic Gate] Safety, Caloric Floor & Recovery Verification
    -> [LLM Call 2] Weekly Workout Program (processes Call 1 validated output)
    -> [LLM Call 3] Meal Timing, Hydration & Recovery Plan (processes Call 2 workout output)
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

from shared.llm_client import LLMClient, extract_json
from shared.telemetry import ExecutionTrace

ASSESSMENT_PROMPT = """You are Step 1 in an Agentic Prompt Chain (Physiological Assessment & Target Planner).
Given ONLY the user's primary fitness goal, weight (kg), experience level, and gender,
compute their baseline training frequency, split, and daily macronutrient targets.

Respond ONLY with valid JSON:
{
  "split_name": "...",
  "recommended_days_per_week": 3-6,
  "rest_days": 1-4,
  "estimated_tdee_kcal": 1500-4000,
  "target_calories": 1200-4200,
  "daily_protein_g": 60-260,
  "daily_carbs_g": 80-500,
  "daily_fats_g": 35-140,
  "hydration_liters": 2.0-5.0,
  "rationale": "..."
}"""

WORKOUT_CHAIN_PROMPT = """You are Step 2 in an Agentic Prompt Chain (Workout Program Builder).
Process the validated Step 1 physiological targets and build a structured weekly workout routine
(warm-up, exercises, sets, reps, rest intervals, and progression) matched to the athlete's
experience level, goal, and gender-appropriate recovery volume."""

NUTRITION_CHAIN_PROMPT = """You are Step 3 in an Agentic Prompt Chain (Nutrition & Recovery Builder).
Process BOTH the validated macro/hydration targets (Step 1) and the weekly workout schedule (Step 2)
to produce a synchronized daily meal structure (training vs. rest days), hydration plan, and recovery checklist."""


@dataclass(frozen=True)
class FitnessProfile:
    """Only the four required user inputs collected from the terminal."""

    goal: str
    weight_kg: float
    experience_level: str
    gender: str


@dataclass(frozen=True)
class FitnessBlueprint:
    """Structured output produced by LLM Call 1 and verified by the Gate."""

    split_name: str
    recommended_days_per_week: int
    rest_days: int
    estimated_tdee_kcal: int
    target_calories: int
    daily_protein_g: int
    daily_carbs_g: int
    daily_fats_g: int
    hydration_liters: float
    rationale: str


@dataclass(frozen=True)
class GateCheckResult:
    """Programmatic validation gate between LLM Call 1 and LLM Call 2."""

    passed: bool
    adjustments: list[str]
    notes: str


@dataclass(frozen=True)
class PromptChainingResult:
    """Complete chained output and telemetry trace across all steps."""

    profile: FitnessProfile
    blueprint: FitnessBlueprint
    gate_check: GateCheckResult
    workout_schedule: str
    nutrition_recovery_plan: str
    trace: ExecutionTrace

    def to_dict(self) -> dict:
        return {
            "profile": asdict(self.profile),
            "blueprint": asdict(self.blueprint),
            "gate_check": asdict(self.gate_check),
            "workout_schedule": self.workout_schedule,
            "nutrition_recovery_plan": self.nutrition_recovery_plan,
            "trace": self.trace.to_dict(),
        }


def _compute_baseline_physiology(profile: FitnessProfile) -> FitnessBlueprint:
    """Deterministic physiological reference model for mock mode & fallback recovery."""
    weight = max(35.0, min(200.0, float(profile.weight_kg)))
    gender = profile.gender.lower().strip()
    level = profile.experience_level.lower().strip()
    goal = profile.goal.lower().strip()

    # Gender & activity-tier maintenance multiplier (kcal/kg/day)
    base_factor = 32.5 if gender == "male" else (29.5 if gender == "female" else 31.0)
    level_activity_bonus = {"beginner": 0.0, "intermediate": 1.5, "advanced": 3.0}.get(level, 0.0)
    tdee = round(weight * (base_factor + level_activity_bonus))

    # Goal-specific caloric delta, protein factor, and split
    if any(k in goal for k in ("muscle", "bulk", "hypertrophy", "gain", "strength")):
        target_calories = tdee + 300
        protein_g = round(weight * 2.0)
        goal_focus = "Caloric surplus (+300 kcal) with 2.0 g/kg protein for lean hypertrophy."
    elif any(k in goal for k in ("fat", "loss", "cut", "shred", "weight", "lean")):
        target_calories = tdee - 450
        protein_g = round(weight * 2.1)
        goal_focus = "Controlled caloric deficit (-450 kcal) with high protein (2.1 g/kg) to preserve lean mass."
    elif any(k in goal for k in ("endurance", "run", "5k", "stamina", "cardio")):
        target_calories = tdee + 100
        protein_g = round(weight * 1.6)
        goal_focus = "Aerobic energy support (+100 kcal) with carbohydrate emphasis and 1.6 g/kg protein."
    else:
        target_calories = tdee
        protein_g = round(weight * 1.7)
        goal_focus = "Maintenance energy balance with balanced strength and cardiovascular conditioning."

    # Experience-level training frequency & split
    if level == "beginner":
        days = 3
        split = "3-Day Full-Body Foundation Split"
    elif level == "intermediate":
        days = 4
        split = "4-Day Upper / Lower Split"
    else:
        days = 5
        split = "5-Day Push / Pull / Legs + Upper/Lower Split"

    fats_g = max(45, round(weight * 0.85))
    remaining_kcal = max(320, target_calories - (protein_g * 4 + fats_g * 9))
    carbs_g = round(remaining_kcal / 4)
    hydration = round(max(2.0, weight * 0.035), 1)

    return FitnessBlueprint(
        split_name=split,
        recommended_days_per_week=days,
        rest_days=7 - days,
        estimated_tdee_kcal=tdee,
        target_calories=target_calories,
        daily_protein_g=protein_g,
        daily_carbs_g=carbs_g,
        daily_fats_g=fats_g,
        hydration_liters=hydration,
        rationale=f"Computed for {weight:.1f} kg {gender} ({level}): {goal_focus}",
    )


def _mock_assessment(profile: FitnessProfile) -> str:
    return json.dumps(asdict(_compute_baseline_physiology(profile)))


def validate_blueprint_gate(
    raw_bp: FitnessBlueprint,
    profile: FitnessProfile,
) -> tuple[FitnessBlueprint, GateCheckResult]:
    """Programmatic Gate: enforce safe caloric floor, protein-per-kg bounds, and recovery days."""
    adjustments: list[str] = []
    gender = profile.gender.lower().strip()
    level = profile.experience_level.lower().strip()
    weight = max(35.0, float(profile.weight_kg))

    min_kcal = 1500 if gender == "male" else (1200 if gender == "female" else 1350)
    target_kcal = max(min_kcal, min(4200, raw_bp.target_calories))
    if target_kcal != raw_bp.target_calories:
        adjustments.append(
            f"Caloric floor/ceiling gate ({gender}): adjusted {raw_bp.target_calories} -> {target_kcal} kcal."
        )

    min_prot = round(weight * 1.2)
    max_prot = round(weight * 2.5)
    protein_g = max(min_prot, min(max_prot, raw_bp.daily_protein_g))
    if protein_g != raw_bp.daily_protein_g:
        adjustments.append(
            f"Protein safety gate ({weight:.1f} kg): adjusted {raw_bp.daily_protein_g}g -> {protein_g}g."
        )

    days = max(2, min(6, raw_bp.recommended_days_per_week))
    if level == "beginner" and days > 4:
        days = 4
        adjustments.append("Beginner recovery gate: capped weekly sessions at 4 days (>= 3 rest days).")

    hydration = round(max(2.0, min(5.0, raw_bp.hydration_liters)), 1)

    validated = FitnessBlueprint(
        split_name=raw_bp.split_name,
        recommended_days_per_week=days,
        rest_days=7 - days,
        estimated_tdee_kcal=raw_bp.estimated_tdee_kcal,
        target_calories=target_kcal,
        daily_protein_g=protein_g,
        daily_carbs_g=max(80, raw_bp.daily_carbs_g),
        daily_fats_g=max(35, raw_bp.daily_fats_g),
        hydration_liters=hydration,
        rationale=raw_bp.rationale,
    )
    gate = GateCheckResult(
        passed=True,
        adjustments=adjustments,
        notes=(
            "Step 1 targets passed all physiological safety checks."
            if not adjustments
            else "Applied physiological safety gate adjustments before Step 2."
        ),
    )
    return validated, gate


def _mock_workout_from_chain(blueprint: FitnessBlueprint, profile: FitnessProfile) -> str:
    level = profile.experience_level.lower().strip()
    gender = profile.gender.lower().strip()
    goal = profile.goal.lower().strip()

    if level == "beginner":
        rep_scheme, rpe = "3 sets x 10-12 reps (90s rest)", "RPE 6-7 (focus on movement mastery)"
    elif level == "intermediate":
        rep_scheme, rpe = "4 sets x 8-10 reps (90-120s rest)", "RPE 7-8 (progressive overload)"
    else:
        rep_scheme, rpe = "4-5 sets x 5-8 reps compounds / 3x12 accessories (2m rest)", "RPE 8-9 (periodized)"

    if gender == "female":
        balance_note = "Emphasis balanced across glutes/posterior chain, upper-back posture, and core stability."
    elif gender == "male":
        balance_note = "Emphasis balanced across chest/shoulders push, lats/upper-back pull, and lower-body compounds."
    else:
        balance_note = "Balanced full-kinetic-chain programming across push, pull, hinge, squat, and core."

    cardio = (
        "25-30 min Zone-2 incline walk/jog post-session"
        if any(k in goal for k in ("fat", "loss", "cut", "endurance", "5k", "cardio"))
        else "10-15 min low-impact Zone-2 conditioning on active recovery days"
    )

    lines = [
        f"Program Chained from Step 1: {blueprint.split_name}",
        f"Athlete: {profile.weight_kg:.1f} kg | {profile.gender.title()} | {profile.experience_level.title()} | Goal: {profile.goal}",
        f"Programming Standard: {rep_scheme} @ {rpe}",
        f"Biomechanical Focus: {balance_note}",
        "",
        f"Weekly Schedule ({blueprint.recommended_days_per_week} Training Days / {blueprint.rest_days} Rest Days):",
    ]
    day_templates = [
        "Lower-Body & Core (Goblet/Barbell Squat, Romanian Deadlift, Lunges, Plank)",
        "Upper-Body Push/Pull (Chest Press, Bent-Over/Cable Row, Overhead Press, Lat Pulldown)",
        "Full-Body / Posterior Chain (Hip Thrust or Deadlift, Incline Press, Face Pulls, Split Squats)",
        "Upper Hypertrophy & Arms (Incline DB Press, Seated Row, Lateral Raises, Bicep/Tricep Superset)",
        "Conditioning & Weak-Point Accessories (Sled/Rowing Intervals, Core Circuit, Mobility)",
    ]
    for day in range(1, 8):
        if day <= blueprint.recommended_days_per_week:
            focus = day_templates[(day - 1) % len(day_templates)]
            lines.append(f"- Day {day} [TRAIN]: 5m dynamic warm-up -> {focus} -> {cardio}")
        else:
            lines.append(f"- Day {day} [REST]: 8,000+ steps light walk + 10m stretching/mobility")
    return "\n".join(lines)


def _mock_nutrition_from_chain(
    blueprint: FitnessBlueprint,
    profile: FitnessProfile,
    workout_schedule: str,
) -> str:
    train_days = blueprint.recommended_days_per_week
    per_meal_protein = max(25, round(blueprint.daily_protein_g / 4))
    has_cardio = "zone-2" in workout_schedule.lower() or "conditioning" in workout_schedule.lower()
    pre_carbs = round(blueprint.daily_carbs_g * 0.30)
    post_carbs = round(blueprint.daily_carbs_g * 0.35)

    return (
        f"Nutrition & Recovery Plan (Chained from Step 2 {train_days}-Day Schedule):\n"
        f"- Daily Macro Budget: {blueprint.target_calories} kcal (TDEE ~{blueprint.estimated_tdee_kcal} kcal)\n"
        f"  Protein: {blueprint.daily_protein_g}g | Carbs: {blueprint.daily_carbs_g}g | Fats: {blueprint.daily_fats_g}g\n"
        f"- Meal Distribution (4 Meals/Day): Target ~{per_meal_protein}g protein per meal.\n"
        f"- Training-Day Fueling ({train_days} days/wk):\n"
        f"  * Pre-Workout (60-90m before): ~{pre_carbs}g complex carbs + {per_meal_protein}g lean protein\n"
        f"  * Post-Workout (within 2h): ~{post_carbs}g carbs + {per_meal_protein}g protein to replenish glycogen\n"
        f"- Hydration (for {profile.weight_kg:.1f} kg): {blueprint.hydration_liters:.1f} L/day"
        + (" (+500 ml electrolytes on cardio/conditioning sessions)" if has_cardio else "")
        + "\n- Recovery Protocol: 7.5-8.5 hours sleep; track weekly weight trend (7-day rolling average) before adjusting calories."
    )


def run_prompt_chaining_workflow(
    profile: FitnessProfile,
    client: LLMClient | None = None,
) -> PromptChainingResult:
    """Execute strict Agentic Prompt Chaining: Profile -> Call 1 -> Gate -> Call 2 -> Call 3."""
    wall_start = time.perf_counter()
    active_client = client or LLMClient()
    trace = ExecutionTrace(workflow_name="01_Prompt_Chaining")

    # LLM Call 1: Compute personalized physiological targets from the 4 inputs
    step1_input = (
        f"Primary Fitness Goal: {profile.goal}\n"
        f"Body Weight (kg): {profile.weight_kg}\n"
        f"Experience Level: {profile.experience_level}\n"
        f"Gender: {profile.gender}"
    )
    res1 = active_client.complete(
        ASSESSMENT_PROMPT,
        step1_input,
        tier="fast",
        role="step1_physiological_assessment",
        temperature=0.2,
        mock_handler=lambda _: _mock_assessment(profile),
    )
    fallback_bp = _compute_baseline_physiology(profile)
    try:
        parsed = extract_json(res1.content)
        raw_bp = FitnessBlueprint(
            split_name=str(parsed.get("split_name", fallback_bp.split_name)),
            recommended_days_per_week=int(parsed.get("recommended_days_per_week", fallback_bp.recommended_days_per_week)),
            rest_days=int(parsed.get("rest_days", fallback_bp.rest_days)),
            estimated_tdee_kcal=int(parsed.get("estimated_tdee_kcal", fallback_bp.estimated_tdee_kcal)),
            target_calories=int(parsed.get("target_calories", fallback_bp.target_calories)),
            daily_protein_g=int(parsed.get("daily_protein_g", fallback_bp.daily_protein_g)),
            daily_carbs_g=int(parsed.get("daily_carbs_g", fallback_bp.daily_carbs_g)),
            daily_fats_g=int(parsed.get("daily_fats_g", fallback_bp.daily_fats_g)),
            hydration_liters=float(parsed.get("hydration_liters", fallback_bp.hydration_liters)),
            rationale=str(parsed.get("rationale", fallback_bp.rationale)),
        )
        bp_status = "ok"
    except Exception:
        raw_bp = fallback_bp
        bp_status = "fallback_default"
    trace.add_step(res1.to_step_telemetry(1, status=bp_status, note=f"split={raw_bp.split_name}"))

    # Programmatic Gate: Verify physiological safety before chaining to Step 2
    validated_bp, gate_check = validate_blueprint_gate(raw_bp, profile)

    # LLM Call 2: Process Step 1's validated output -> build Weekly Workout Program
    step2_input = (
        f"Athlete Profile: goal={profile.goal}, weight_kg={profile.weight_kg}, "
        f"experience_level={profile.experience_level}, gender={profile.gender}\n\n"
        f"[Output from Step 1 (Gate-Validated)]\n{json.dumps(asdict(validated_bp), indent=2)}"
    )
    res2 = active_client.complete(
        WORKOUT_CHAIN_PROMPT,
        step2_input,
        tier="standard",
        role="step2_workout_program_builder",
        temperature=0.3,
        mock_handler=lambda _: _mock_workout_from_chain(validated_bp, profile),
    )
    trace.add_step(res2.to_step_telemetry(2, note=f"days={validated_bp.recommended_days_per_week}"))

    # LLM Call 3: Process Step 2's workout schedule + Step 1 targets -> Meal & Recovery Plan
    step3_input = (
        f"Athlete Weight: {profile.weight_kg} kg | Goal: {profile.goal}\n"
        f"[Step 1 Validated Macros]\n{json.dumps(asdict(validated_bp), indent=2)}\n\n"
        f"[Output from Step 2 (Weekly Workout Program)]\n{res2.content}"
    )
    res3 = active_client.complete(
        NUTRITION_CHAIN_PROMPT,
        step3_input,
        tier="standard",
        role="step3_meal_and_recovery_builder",
        temperature=0.3,
        mock_handler=lambda _: _mock_nutrition_from_chain(validated_bp, profile, res2.content),
    )
    trace.add_step(res3.to_step_telemetry(3))
    trace.wall_latency_ms = (time.perf_counter() - wall_start) * 1000.0

    return PromptChainingResult(
        profile=profile,
        blueprint=validated_bp,
        gate_check=gate_check,
        workout_schedule=res2.content,
        nutrition_recovery_plan=res3.content,
        trace=trace,
    )
