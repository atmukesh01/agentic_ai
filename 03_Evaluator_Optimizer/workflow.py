"""Evaluator-Optimizer Workflow (Fitness Domain): iterative Workout Designer <-> Fitness Critic loop."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass

from shared.llm_client import LLMClient, extract_json
from shared.telemetry import ExecutionTrace

GENERATOR_SYSTEM_PROMPT = """You are a Certified Personal Trainer & Program Designer.
Create a safe, balanced, practical workout plan for the user's fitness request.
If evaluator feedback is provided, fix EVERY missing element (warm-up, push/pull/lower balance,
sets/reps/rest/RPE, progression rule, cool-down) concisely."""

EVALUATOR_SYSTEM_PROMPT = """You are a strict Strength & Conditioning Quality Reviewer.
Score the workout plan on four fitness rubric dimensions (integers 1-10):
1. safety_warmup: includes a dedicated dynamic warm-up and cool-down/mobility
2. exercise_balance: covers balanced movement patterns (push, pull, lower-body/core)
3. progressive_overload: specifies exact sets, reps, rest intervals, and weekly progression rule
4. clarity_specificity: clear exercise names and structured formatting without vague filler

Respond ONLY with valid JSON:
{
  "verdict": "PASS|NEEDS_REVISION",
  "score": 1-10,
  "rubric": {"safety_warmup": 1-10, "exercise_balance": 1-10, "progressive_overload": 1-10, "clarity_specificity": 1-10},
  "feedback": "..."
}"""


@dataclass(frozen=True)
class RubricScores:
    """Four-dimension fitness rubric scores for a workout draft."""

    safety_warmup: int
    exercise_balance: int
    progressive_overload: int
    clarity_specificity: int


@dataclass(frozen=True)
class EvaluationResult:
    """Structured critique returned by the Fitness Evaluator LLM."""

    verdict: str
    score: int
    rubric: RubricScores
    feedback: str


@dataclass(frozen=True)
class IterationRecord:
    """Trace of a single workout generation -> critique cycle."""

    iteration: int
    draft: str
    evaluation: EvaluationResult


@dataclass(frozen=True)
class OptimizerResult:
    """Final workout plan, score progression, and full telemetry."""

    task: str
    accepted: bool
    target_score: int
    iterations_used: int
    score_progression: list[int]
    score_delta: int
    final_output: str
    history: list[IterationRecord]
    trace: ExecutionTrace

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "accepted": self.accepted,
            "target_score": self.target_score,
            "iterations_used": self.iterations_used,
            "score_progression": self.score_progression,
            "score_delta": self.score_delta,
            "final_output": self.final_output,
            "history": [
                {
                    "iteration": h.iteration,
                    "draft": h.draft,
                    "evaluation": {
                        "verdict": h.evaluation.verdict,
                        "score": h.evaluation.score,
                        "rubric": asdict(h.evaluation.rubric),
                        "feedback": h.evaluation.feedback,
                    },
                }
                for h in self.history
            ],
            "trace": self.trace.to_dict(),
        }


def _mock_generate(task: str, feedback: str | None, iteration: int) -> str:
    topic = task.strip().rstrip(".")
    if iteration == 1 or not feedback:
        return (
            f"Draft Plan for {topic}:\n"
            "Just do push-ups, squats, and some cardio until tired 3 times a week. "
            "Push yourself hard to see rapid results!"
        )

    if iteration == 2:
        return (
            f"Revised Plan for {topic}:\n"
            "- Push: Dumbbell Bench Press — 3x10 (90s rest)\n"
            "- Pull: One-Arm Dumbbell Row — 3x10 (90s rest)\n"
            "- Lower/Core: Goblet Squat — 3x10, Plank — 3x40s\n"
            "- Cool-down: 5 min stretching."
        )

    return (
        f"Polished Program — {topic}:\n"
        "- Dynamic Warm-up (5 min): Arm circles, bodyweight squats, hip hinges, scapular push-ups.\n"
        "- Main Circuit (Push / Pull / Lower / Core):\n"
        "  1. Dumbbell Floor/Bench Press (Push): 3x8-10 @ RPE 7-8, 90s rest\n"
        "  2. One-Arm Dumbbell Row (Pull): 3x8-10/side @ RPE 7-8, 90s rest\n"
        "  3. Goblet Squat (Lower): 3x10-12 @ RPE 8, 90s rest\n"
        "  4. Dead Bug / Forearm Plank (Core): 3x45s, 60s rest\n"
        "- Progressive Overload Rule: Add 1 rep per set each week; once top rep target is clean, increase load by 2.5 kg.\n"
        "- Cool-down (5 min): Thoracic rotation, hamstring stretch, and nasal recovery breathing."
    )


def _mock_evaluate(draft: str, target_score: int) -> str:
    lower = draft.lower()
    issues: list[str] = []

    has_warmup = "warm-up" in lower or "warm up" in lower
    has_cooldown = "cool-down" in lower or "cool down" in lower or "stretching" in lower
    has_balance = all(k in lower for k in ("push", "pull", "squat"))
    has_overload = ("overload" in lower or "add 1 rep" in lower or "increase load" in lower) and ("rpe" in lower or "rest" in lower)
    has_sets_reps = bool(re.search(r"\d+x\d+", lower))

    safety_warmup = 9 if (has_warmup and has_cooldown) else (6 if has_cooldown else 3)
    exercise_balance = 9 if has_balance else 4
    progressive_overload = 9 if (has_overload and has_sets_reps) else (6 if has_sets_reps else 3)
    clarity_specificity = 9 if (has_sets_reps and len(draft.split()) >= 40) else 5

    if not has_warmup:
        issues.append("Add a 5-minute dynamic warm-up to reduce injury risk.")
    if not has_cooldown:
        issues.append("Include a structured cool-down / mobility finisher.")
    if not has_balance:
        issues.append("Balance movement patterns across push, pull, and lower-body exercises.")
    if not has_overload:
        issues.append("Specify exact RPE/rest times and a progressive overload rule.")

    overall = round((safety_warmup + exercise_balance + progressive_overload + clarity_specificity) / 4)
    passed = (not issues) and (overall >= target_score)

    return json.dumps(
        {
            "verdict": "PASS" if passed else "NEEDS_REVISION",
            "score": overall,
            "rubric": {
                "safety_warmup": safety_warmup,
                "exercise_balance": exercise_balance,
                "progressive_overload": progressive_overload,
                "clarity_specificity": clarity_specificity,
            },
            "feedback": (
                "Balanced push/pull/lower plan with warm-up, cool-down, sets/reps/RPE, and progressive overload."
                if passed
                else " ".join(issues)
            ),
        }
    )


def _clamp_score(val: object, default: int = 5) -> int:
    try:
        return max(1, min(10, int(val)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _parse_evaluation(raw_text: str, target_score: int) -> EvaluationResult:
    try:
        data = extract_json(raw_text)
    except Exception:
        return EvaluationResult(
            verdict="NEEDS_REVISION",
            score=5,
            rubric=RubricScores(5, 5, 5, 5),
            feedback=f"Evaluator did not return valid JSON; raw feedback: {raw_text}",
        )

    rubric_raw = data.get("rubric") or {}
    rubric = RubricScores(
        safety_warmup=_clamp_score(rubric_raw.get("safety_warmup"), 6),
        exercise_balance=_clamp_score(rubric_raw.get("exercise_balance"), 6),
        progressive_overload=_clamp_score(rubric_raw.get("progressive_overload"), 6),
        clarity_specificity=_clamp_score(rubric_raw.get("clarity_specificity"), 6),
    )

    score = _clamp_score(data.get("score"), 5)
    verdict = str(data.get("verdict", "NEEDS_REVISION")).upper().strip()
    if verdict not in {"PASS", "NEEDS_REVISION"}:
        verdict = "PASS" if score >= target_score else "NEEDS_REVISION"
    if verdict == "PASS" and score < target_score:
        verdict = "NEEDS_REVISION"

    feedback = re.sub(r"\s+", " ", str(data.get("feedback", ""))).strip()
    return EvaluationResult(verdict=verdict, score=score, rubric=rubric, feedback=feedback)


def run_evaluator_optimizer_workflow(
    task: str,
    *,
    max_iterations: int = 4,
    target_score: int = 8,
    client: LLMClient | None = None,
) -> OptimizerResult:
    """Run the Workout Designer <-> Fitness Evaluator loop until PASS or max_iterations."""
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")
    if target_score < 1 or target_score > 10:
        raise ValueError("target_score must be between 1 and 10.")

    wall_start = time.perf_counter()
    active_client = client or LLMClient()
    trace = ExecutionTrace(workflow_name="03_Evaluator_Optimizer")

    history: list[IterationRecord] = []
    latest_feedback: str | None = None
    latest_draft = ""
    accepted = False
    step_counter = 1

    for iteration in range(1, max_iterations + 1):
        if latest_feedback is None:
            gen_prompt = f"Design a workout plan for: {task}"
        else:
            gen_prompt = (
                f"Fitness Request: {task}\n\n"
                f"Previous Draft:\n{latest_draft}\n\n"
                f"Evaluator Feedback to Fix:\n{latest_feedback}"
            )

        gen_res = active_client.complete(
            GENERATOR_SYSTEM_PROMPT,
            gen_prompt,
            tier="standard",
            role=f"workout_designer_iter_{iteration}",
            temperature=0.4,
            mock_handler=lambda _, fb=latest_feedback, it=iteration: _mock_generate(task, fb, it),
        )
        latest_draft = gen_res.content
        trace.add_step(gen_res.to_step_telemetry(step_counter))
        step_counter += 1

        eval_prompt = f"Target Request: {task}\nMinimum Passing Score: {target_score}/10\n\nWorkout Plan:\n{latest_draft}"
        eval_res = active_client.complete(
            EVALUATOR_SYSTEM_PROMPT,
            eval_prompt,
            tier="smart",
            role=f"fitness_critic_iter_{iteration}",
            temperature=0.0,
            mock_handler=lambda _, d=latest_draft: _mock_evaluate(d, target_score),
        )
        evaluation = _parse_evaluation(eval_res.content, target_score)
        trace.add_step(
            eval_res.to_step_telemetry(
                step_counter,
                status="passed" if evaluation.verdict == "PASS" else "revise",
                note=f"score={evaluation.score}/10",
            )
        )
        step_counter += 1

        history.append(
            IterationRecord(
                iteration=iteration,
                draft=latest_draft,
                evaluation=evaluation,
            )
        )

        if evaluation.verdict == "PASS":
            accepted = True
            break

        latest_feedback = evaluation.feedback

    trace.wall_latency_ms = (time.perf_counter() - wall_start) * 1000.0
    progression = [rec.evaluation.score for rec in history]
    score_delta = progression[-1] - progression[0] if len(progression) >= 2 else 0

    return OptimizerResult(
        task=task,
        accepted=accepted,
        target_score=target_score,
        iterations_used=len(history),
        score_progression=progression,
        score_delta=score_delta,
        final_output=latest_draft,
        history=history,
        trace=trace,
    )
