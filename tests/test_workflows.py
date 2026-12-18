"""Automated unit and integration tests for the three Fitness LLM workflows."""

from __future__ import annotations

import importlib
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmark import run_benchmark  # noqa: E402
from shared.llm_client import LLMClient, extract_json  # noqa: E402

chaining_wf = importlib.import_module("01_Prompt_Chaining.workflow")
routing_wf = importlib.import_module("02_Routing.workflow")
eval_opt_wf = importlib.import_module("03_Evaluator_Optimizer.workflow")


class TestSharedClientAndTelemetry(unittest.TestCase):
    def test_extract_json_handles_fences(self) -> None:
        raw = 'Result:\n```json\n{"category": "nutrition_macros", "score": 9}\n```'
        parsed = extract_json(raw)
        self.assertEqual(parsed["category"], "nutrition_macros")
        self.assertEqual(parsed["score"], 9)

    def test_mock_mode_records_tokens_and_cost(self) -> None:
        client = LLMClient(mode="mock")
        res = client.complete("System prompt", "Fitness user prompt", tier="fast", role="tester")
        self.assertEqual(res.mode, "mock")
        self.assertGreater(res.prompt_tokens, 0)
        self.assertGreater(res.completion_tokens, 0)
        self.assertGreater(res.estimated_cost_usd, 0.0)

    def test_live_mode_requires_api_key(self) -> None:
        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in {"OPENAI_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"}
        }
        with patch.dict(os.environ, clean_env, clear=True):
            with patch("shared.llm_client.load_dotenv_file"):
                with self.assertRaises(RuntimeError):
                    LLMClient(mode="live")

    def test_live_mode_detects_gemini_and_groq_providers(self) -> None:
        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in {"OPENAI_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"}
        }
        with patch.dict(os.environ, {**clean_env, "GEMINI_API_KEY": "test-gemini-key"}, clear=True):
            with patch("shared.llm_client.load_dotenv_file"):
                client = LLMClient(mode="live")
                self.assertEqual(client.provider_name, "gemini")
                self.assertEqual(client.resolve_model("fast"), "gemini-2.5-flash")
                self.assertEqual(client.resolve_model("smart"), "gemini-2.5-pro")

        with patch.dict(os.environ, {**clean_env, "GROQ_API_KEY": "test-groq-key"}, clear=True):
            with patch("shared.llm_client.load_dotenv_file"):
                client = LLMClient(mode="live")
                self.assertEqual(client.provider_name, "groq")
                self.assertEqual(client.resolve_model("fast"), "llama-3.1-8b-instant")
                self.assertEqual(client.resolve_model("smart"), "llama-3.3-70b-versatile")


class TestPromptChainingWorkflow(unittest.TestCase):
    def setUp(self) -> None:
        self.client = LLMClient(mode="mock")

    def test_gate_enforces_caloric_floor_and_beginner_cap(self) -> None:
        profile = chaining_wf.FitnessProfile(
            goal="fat loss",
            weight_kg=55.0,
            experience_level="beginner",
            gender="female",
        )
        unsafe_bp = chaining_wf.FitnessBlueprint(
            split_name="Extreme 6-Day Cut",
            recommended_days_per_week=6,
            rest_days=1,
            estimated_tdee_kcal=1650,
            target_calories=950,
            daily_protein_g=40,
            daily_carbs_g=90,
            daily_fats_g=40,
            hydration_liters=2.0,
            rationale="Synthetic unsafe LLM output to test gate.",
        )
        validated, gate = chaining_wf.validate_blueprint_gate(unsafe_bp, profile)
        self.assertTrue(gate.passed)
        self.assertEqual(validated.target_calories, 1200)
        self.assertEqual(validated.daily_protein_g, 66)
        self.assertEqual(validated.recommended_days_per_week, 4)
        self.assertEqual(len(gate.adjustments), 3)

    def test_muscle_gain_chain_computes_weight_based_macros_and_schedule(self) -> None:
        profile = chaining_wf.FitnessProfile(
            goal="muscle gain",
            weight_kg=75.0,
            experience_level="intermediate",
            gender="male",
        )
        res = chaining_wf.run_prompt_chaining_workflow(profile, client=self.client)
        self.assertEqual(res.blueprint.recommended_days_per_week, 4)
        self.assertEqual(res.blueprint.daily_protein_g, 150)
        self.assertIn("4-Day Upper / Lower Split", res.workout_schedule)
        self.assertIn("kcal", res.nutrition_recovery_plan)
        self.assertEqual(len(res.trace.steps), 3)


class TestRoutingWorkflow(unittest.TestCase):
    def setUp(self) -> None:
        self.client = LLMClient(mode="mock")

    def test_routes_general_wellness_easy_to_fast_tier(self) -> None:
        res = routing_wf.run_routing_workflow(
            "How many daily steps and hours of sleep do I need?",
            client=self.client,
        )
        self.assertEqual(res.decision.category, "general_wellness")
        self.assertEqual(res.decision.difficulty, "easy")
        self.assertEqual(res.selected_tier, "fast")

    def test_low_confidence_query_escalates_to_smart_tier(self) -> None:
        res = routing_wf.run_routing_workflow("Fitness tips", client=self.client)
        self.assertTrue(res.decision.escalated_by_confidence_gate)
        self.assertEqual(res.selected_tier, "smart")

    def test_routes_nutrition_macros_with_reference(self) -> None:
        res = routing_wf.run_routing_workflow(
            "How much protein and water should I consume daily for muscle gain?",
            client=self.client,
        )
        self.assertEqual(res.decision.category, "nutrition_macros")
        self.assertIn("1.6-2.2 g/kg", res.response)

    def test_routes_workout_training_to_smart_when_complex(self) -> None:
        res = routing_wf.run_routing_workflow(
            "Design a 4-day push pull split with progressive overload.",
            client=self.client,
        )
        self.assertEqual(res.decision.category, "workout_training")
        self.assertEqual(res.selected_tier, "smart")

    def test_routes_injury_recovery_with_safety_protocol(self) -> None:
        res = routing_wf.run_routing_workflow(
            "My lower back hurts with sharp pain after deadlifts.",
            client=self.client,
        )
        self.assertEqual(res.decision.category, "injury_recovery")
        self.assertEqual(res.selected_tier, "smart")
        self.assertIn("Safety Protocol", res.response)


class TestEvaluatorOptimizerWorkflow(unittest.TestCase):
    def setUp(self) -> None:
        self.client = LLMClient(mode="mock")

    def test_iterates_with_fitness_rubric_until_accepted(self) -> None:
        res = eval_opt_wf.run_evaluator_optimizer_workflow(
            "30-minute dumbbell full-body workout",
            max_iterations=4,
            target_score=8,
            client=self.client,
        )
        self.assertTrue(res.accepted)
        self.assertEqual(res.iterations_used, 3)
        self.assertGreater(res.score_delta, 0)
        self.assertEqual(res.history[0].evaluation.verdict, "NEEDS_REVISION")
        self.assertEqual(res.history[-1].evaluation.verdict, "PASS")
        self.assertGreaterEqual(res.history[-1].evaluation.score, 8)
        self.assertIn("Dynamic Warm-up", res.final_output)
        self.assertEqual(len(res.trace.steps), 6)

    def test_respects_max_iterations_stop_guard(self) -> None:
        res = eval_opt_wf.run_evaluator_optimizer_workflow(
            "30-minute dumbbell full-body workout",
            max_iterations=1,
            target_score=8,
            client=self.client,
        )
        self.assertFalse(res.accepted)
        self.assertEqual(res.iterations_used, 1)


class TestBenchmarkSuite(unittest.TestCase):
    def test_fitness_benchmark_passes_all_baselines(self) -> None:
        summary = run_benchmark(client=LLMClient(mode="mock"), save_reports=False)
        self.assertEqual(summary.chaining_pass_rate, 1.0)
        self.assertEqual(summary.routing_accuracy, 1.0)
        self.assertEqual(summary.eval_opt_acceptance_rate, 1.0)


if __name__ == "__main__":
    unittest.main()
