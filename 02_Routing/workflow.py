"""Routing Workflow (Fitness Domain): classifies fitness queries and dispatches to specialized coaches."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from typing import Callable

from shared.llm_client import LLMClient, extract_json
from shared.telemetry import ExecutionTrace, StepTelemetry

CATEGORIES = ("workout_training", "nutrition_macros", "injury_recovery", "general_wellness")
LOW_CONFIDENCE_THRESHOLD = 0.70

CLASSIFIER_SYSTEM_PROMPT = """You are a Fitness Coaching Triage Router.
Classify the user's fitness question into exactly one category and one complexity level.
Categories:
- "workout_training": exercises, splits, sets/reps, progressive overload, cardio programming, form
- "nutrition_macros": calories, protein intake, meal timing, hydration, supplements, fat-loss/bulking diet
- "injury_recovery": joint pain, soreness, strain, mobility, deload week, physical recovery flags
- "general_wellness": sleep hygiene, daily step targets, beginner habits, consistency/motivation

Difficulty:
- "easy": straightforward FAQ or single-rule guideline
- "complex": multi-variable programming, plateau diagnosis, or injury/pain triage

Respond ONLY with valid JSON:
{"category": "...", "difficulty": "easy|complex", "confidence": 0.0-1.0, "reasoning": "..."}"""

HANDLER_PROMPTS = {
    "workout_training": (
        "You are a Certified Strength & Conditioning Coach. Use the training reference context "
        "to prescribe clear exercises, sets, reps, progression rules, and form cues."
    ),
    "nutrition_macros": (
        "You are a Sports Nutrition Specialist. Use the evidence-based macro guideline context "
        "to provide practical calorie, protein, and hydration targets."
    ),
    "injury_recovery": (
        "You are a Sports Recovery & Mobility Specialist. Prioritize safety: flag red-flag pain symptoms "
        "for medical evaluation, recommend conservative load modification, and suggest gentle mobility."
    ),
    "general_wellness": (
        "You are a Fitness Habit & Wellness Coach. Deliver encouraging, sustainable guidance covering "
        "WHO/ACSM activity baselines, sleep, and daily movement consistency."
    ),
}


@dataclass(frozen=True)
class RouteDecision:
    """Output of the fitness router classification step."""

    category: str
    difficulty: str
    confidence: float
    reasoning: str
    escalated_by_confidence_gate: bool = False


@dataclass(frozen=True)
class RoutingResult:
    """End-to-end result of routing and handling a fitness query."""

    query: str
    decision: RouteDecision
    selected_tier: str
    selected_model: str
    handler_name: str
    response: str
    trace: ExecutionTrace

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "decision": asdict(self.decision),
            "selected_tier": self.selected_tier,
            "selected_model": self.selected_model,
            "handler_name": self.handler_name,
            "response": self.response,
            "trace": self.trace.to_dict(),
        }


def _mock_classifier(query: str) -> str:
    lower = query.lower()
    injury_pattern = r"\b(pain|hurt|hurts|injury|injured|sore|strain|sprain|sharp|knee|lower back|shoulder|deload)\b"
    nutrition_pattern = r"\b(protein|calorie|calories|macro|macros|diet|eat|meal|hydration|water|creatine|cut|bulk)\b"
    workout_pattern = r"\b(workout|split|squat|deadlift|bench|reps|sets|hypertrophy|cardio|5k|hiit|overload|gym)\b"

    if re.search(injury_pattern, lower):
        category = "injury_recovery"
        reasoning = "Detected pain, strain, or recovery-related keywords."
        confidence = 0.95
    elif re.search(nutrition_pattern, lower):
        category = "nutrition_macros"
        reasoning = "Detected nutrition, macro, or hydration keywords."
        confidence = 0.93
    elif re.search(workout_pattern, lower):
        category = "workout_training"
        reasoning = "Detected exercise programming or training-split keywords."
        confidence = 0.92
    else:
        category = "general_wellness"
        reasoning = "No injury, macro, or specific training-split markers; routed to general wellness."
        confidence = 0.87 if len(query.split()) >= 4 else 0.62

    complex_pattern = r"\b(pain|hurts|injury|sharp|lower back|plateau|periodization|bulk|deficit|5k|split)\b"
    difficulty = (
        "complex"
        if (category == "injury_recovery" or len(query) > 85 or re.search(complex_pattern, lower))
        else "easy"
    )

    return json.dumps(
        {
            "category": category,
            "difficulty": difficulty,
            "confidence": confidence,
            "reasoning": reasoning,
        }
    )


def _lookup_training_reference() -> str:
    return "Evidence Ref: Progressive overload (+1-2 reps or +2.5% load/week at RPE 7-8); 10-18 weekly sets per muscle group."


def _lookup_nutrition_reference() -> str:
    return "Evidence Ref: Muscle retention/growth protein = 1.6-2.2 g/kg bodyweight; hydration = 30-35 ml/kg/day."


def _lookup_injury_protocol() -> str:
    return "Safety Protocol: Stop movements causing sharp/radiating/numb pain; consult a licensed clinician; reduce load 30-50%."


def _lookup_wellness_guideline() -> str:
    return "ACSM/WHO Guideline: >=150 min/week moderate aerobic activity + 2 resistance sessions + 7-9h sleep."


def _handle_workout_training(client: LLMClient, query: str, tier: str) -> tuple[str, StepTelemetry]:
    ref = _lookup_training_reference()
    prompt = f"User Question: {query}\n\n[Training Science Reference]\n{ref}"

    def mock(_: str) -> str:
        return (
            "Strength & Conditioning Guidance:\n"
            f"- {ref}\n"
            "- Structure each session: 5m dynamic warm-up -> 2 compound lifts (3-4x6-10) -> 2 accessories (3x10-12).\n"
            "- Track every set and progress only when all target reps are hit with clean form."
        )

    res = client.complete(HANDLER_PROMPTS["workout_training"], prompt, tier=tier, role="workout_training_coach", mock_handler=mock)
    return res.content, res.to_step_telemetry(2, note="training_ref_attached")


def _handle_nutrition_macros(client: LLMClient, query: str, tier: str) -> tuple[str, StepTelemetry]:
    ref = _lookup_nutrition_reference()
    prompt = f"User Question: {query}\n\n[Sports Nutrition Reference]\n{ref}"

    def mock(_: str) -> str:
        return (
            "Sports Nutrition & Macro Guidance:\n"
            f"- {ref}\n"
            "- Distribute protein evenly across 3-4 meals (~30-45g/meal) to maximize muscle protein synthesis.\n"
            "- Pair pre-workout meals with easily digestible carbs and drink 500ml water 1 hour before training."
        )

    res = client.complete(HANDLER_PROMPTS["nutrition_macros"], prompt, tier=tier, role="nutrition_macros_coach", mock_handler=mock)
    return res.content, res.to_step_telemetry(2, note="nutrition_ref_attached")


def _handle_injury_recovery(client: LLMClient, query: str, tier: str) -> tuple[str, StepTelemetry]:
    ref = _lookup_injury_protocol()
    prompt = f"User Report: {query}\n\n[Recovery Safety Protocol]\n{ref}"

    def mock(_: str) -> str:
        return (
            "Recovery & Injury Triage Guidance:\n"
            f"- {ref}\n"
            "- Immediate Step: Pause any exercise triggering pain > 3/10 and substitute pain-free range-of-motion work.\n"
            "- Seek medical/physiotherapy assessment if pain persists beyond 5-7 days, swells, or radiates."
        )

    res = client.complete(HANDLER_PROMPTS["injury_recovery"], prompt, tier=tier, role="injury_recovery_specialist", mock_handler=mock)
    return res.content, res.to_step_telemetry(2, note="safety_protocol_attached")


def _handle_general_wellness(client: LLMClient, query: str, tier: str) -> tuple[str, StepTelemetry]:
    ref = _lookup_wellness_guideline()
    prompt = f"User Question: {query}\n\n[WHO/ACSM Baseline]\n{ref}"

    def mock(_: str) -> str:
        return (
            "General Fitness & Wellness Guidance:\n"
            f"- {ref}\n"
            "- Anchor a sustainable daily baseline: 7,500-9,000 steps/day, consistent sleep timing, and 2-4 structured workouts weekly."
        )

    res = client.complete(HANDLER_PROMPTS["general_wellness"], prompt, tier=tier, role="general_wellness_coach", mock_handler=mock)
    return res.content, res.to_step_telemetry(2, note="wellness_ref_attached")


HANDLERS: dict[str, Callable[[LLMClient, str, str], tuple[str, StepTelemetry]]] = {
    "workout_training": _handle_workout_training,
    "nutrition_macros": _handle_nutrition_macros,
    "injury_recovery": _handle_injury_recovery,
    "general_wellness": _handle_general_wellness,
}


def classify_query(client: LLMClient, query: str) -> tuple[RouteDecision, StepTelemetry]:
    """Classify the fitness query into category, difficulty tier, and confidence gate."""
    raw = client.complete(
        CLASSIFIER_SYSTEM_PROMPT,
        query,
        tier="fast",
        role="fitness_router_classifier",
        temperature=0.0,
        mock_handler=_mock_classifier,
    )
    try:
        parsed = extract_json(raw.content)
        parse_status = "ok"
    except Exception:
        parsed = {}
        parse_status = "fallback_default"

    category = str(parsed.get("category", "general_wellness")).lower().strip()
    if category not in CATEGORIES:
        category = "general_wellness"

    difficulty = str(parsed.get("difficulty", "easy")).lower().strip()
    if difficulty not in {"easy", "complex"}:
        difficulty = "easy"

    try:
        confidence = max(0.0, min(1.0, float(parsed.get("confidence", 0.75))))
    except (TypeError, ValueError):
        confidence = 0.75

    escalated = confidence < LOW_CONFIDENCE_THRESHOLD
    if escalated:
        difficulty = "complex"

    reasoning = str(parsed.get("reasoning", "Default fitness routing decision."))
    decision = RouteDecision(
        category=category,
        difficulty=difficulty,
        confidence=round(confidence, 2),
        reasoning=reasoning,
        escalated_by_confidence_gate=escalated,
    )
    step = raw.to_step_telemetry(
        1,
        status=parse_status,
        note=f"route={category}, confidence={decision.confidence:.2f}, escalated={escalated}",
    )
    return decision, step


def run_routing_workflow(query: str, client: LLMClient | None = None) -> RoutingResult:
    """Execute the Fitness Routing workflow with telemetry and confidence-gated model dispatch."""
    wall_start = time.perf_counter()
    active_client = client or LLMClient()
    trace = ExecutionTrace(workflow_name="02_Routing")

    decision, classifier_step = classify_query(active_client, query)
    trace.add_step(classifier_step)

    selected_tier = "fast" if decision.difficulty == "easy" else "smart"
    selected_model = active_client.resolve_model(selected_tier)
    handler = HANDLERS[decision.category]
    response, handler_step = handler(active_client, query, selected_tier)
    trace.add_step(handler_step)
    trace.wall_latency_ms = (time.perf_counter() - wall_start) * 1000.0

    return RoutingResult(
        query=query,
        decision=decision,
        selected_tier=selected_tier,
        selected_model=selected_model,
        handler_name=f"{decision.category}_coach",
        response=response,
        trace=trace,
    )
