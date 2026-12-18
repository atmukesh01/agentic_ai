# Academic Project Report: Fitness AI Coaching via Composable LLM Workflows

**Project Title:** Design, Telemetry Instrumentation, and Empirical Evaluation of Composable LLM Workflow Architectures for Personalized Fitness Coaching  
**Architecture Reference:** Anthropic — *Building Effective Agents* (Non-Agent Workflow Patterns)  

---

## 1. Abstract

Monolithic single-prompt LLM interactions struggle when tasked with multi-constraint fitness planning, safety-critical injury triage, and structured exercise programming. This project demonstrates how decomposing fitness coaching into three deterministic, composable **LLM workflow patterns**—**Prompt Chaining** (`01_Prompt_Chaining`), **Routing** (`02_Routing`), and **Evaluator-Optimizer** (`03_Evaluator_Optimizer`)—improves safety compliance, domain specialization, and output quality while keeping latency and token cost bounded. The system runs interactively in the terminal, instruments every LLM step with latency/token/USD-cost telemetry (`ExecutionTrace`), evaluates performance via a labeled benchmark harness (`benchmark.py`), and supports both zero-cost offline **Mock mode** and **Live OpenAI-compatible execution**.

---

## 2. System Architecture

```mermaid
flowchart TB
    CLI["Interactive Terminal Menu (main.py) & Workflow CLIs"] --> WF
    subgraph WF["Three Fitness LLM Workflows"]
        PC["01_Prompt_Chaining: Blueprint -> Recovery Gate -> Workout -> Nutrition"]
        RT["02_Routing: Triage Classifier -> Confidence Gate -> Specialized Coaches"]
        EO["03_Evaluator_Optimizer: Workout Designer <-> 4-Criteria Fitness Critic"]
    end
    WF --> CLIENT["shared/llm_client.py (Auto: Mock <-> Live OpenAI API)"]
    CLIENT --> TEL["shared/telemetry.py (Latency, Tokens, Cost USD, ExecutionTrace)"]
    WF --> BENCH["benchmark.py (Gate Pass Rate, Triage Accuracy, Rubric Gain)"]
```

---

## 3. Workflow Formulations (Fitness Domain)

### 3.1 Workflow 1 — Prompt Chaining (`01_Prompt_Chaining`)
- **Problem:** Generating a workout schedule and nutrition protocol in one prompt often produces unsafe caloric deficits, miscalculated macros, or excessive training frequencies for beginners.
- **Pipeline:**
  1. `step1_physiological_assessment` (`fast` tier): Takes only the user's `primary fitness goal`, `weight (kg)`, `experience level`, and `gender`, computing maintenance TDEE, target calories, protein/carb/fat grams, hydration (`L`), and an experience-matched training split.
  2. **Programmatic Safety Gate (`validate_blueprint_gate`):** Enforces gender-aware caloric floors (`>= 1200` female / `>= 1350` other / `>= 1500` male), weight-scaled protein bounds (`1.2–2.5 g/kg`), and beginner weekly frequency caps ($\le 4$ days).
  3. `step2_workout_program_builder` (`standard` tier): Processes Step 1's gate-validated targets to build a 7-day training and recovery schedule.
  4. `step3_meal_and_recovery_builder` (`standard` tier): Processes Step 2's workout schedule alongside Step 1's macros to generate pre/post-workout fueling, hydration, and sleep guidance.

### 3.2 Workflow 2 — Routing (`02_Routing`)
- **Problem:** Fitness queries span distinct domains—strength programming, macro nutrition, injury pain triage, and general wellness—where a single generic prompt dilutes safety and specificity.
- **Pipeline:**
  1. `fitness_router_classifier` (`fast` tier): Classifies the query into `workout_training`, `nutrition_macros`, `injury_recovery`, or `general_wellness` with a `difficulty` (`easy` | `complex`) and `confidence` score.
  2. **Confidence Gate:** Queries with `confidence < 0.70` automatically escalate to the `smart` model tier (`escalated_by_confidence_gate = True`).
  3. **Domain Reference Injection & Dispatch:** Attaches evidence-based references (progressive overload targets, `1.6–2.2 g/kg` protein guidelines, red-flag pain triage protocol, or WHO/ACSM activity baselines) and invokes the specialized coach on `fast` or `smart`.

### 3.3 Workflow 3 — Evaluator-Optimizer (`03_Evaluator_Optimizer`)
- **Problem:** Initial workout drafts frequently omit warm-ups, push/pull movement balance, or progressive overload rules.
- **Pipeline (Bounded Feedback Loop):**
  1. `workout_designer_iter_k` (`standard` tier): Drafts or revises a workout program based on any prior critic feedback.
  2. `fitness_critic_iter_k` (`smart` tier): Scores the plan on four fitness rubric dimensions (`safety_warmup`, `exercise_balance`, `progressive_overload`, `clarity_specificity`, each `1–10`) and returns `PASS` or `NEEDS_REVISION` with targeted fixes.
  3. **Stopping Condition:** Terminates once `verdict == "PASS"` and `score >= target_score` (default `8/10`), or when `iteration == max_iterations`.

---

## 4. Comparative Trade-Off Analysis

| Workflow Pattern | Primary Strength | Latency Profile | Cost Profile | Fitness Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **Prompt Chaining** | Stepwise accuracy + deterministic safety gate | 3 sequential LLM calls + 1 local gate | Low (`fast` + 2 `standard` calls) | End-to-end workout + nutrition plan generation |
| **Routing** | Domain specialization + tiered model savings | 2 sequential LLM calls | Lowest average cost (`fast` for easy FAQs) | Interactive Q&A across training, diet, and injury triage |
| **Evaluator-Optimizer** | Measurable quality improvement via rubric | $2k$ sequential calls ($k \le \text{max\_iterations}$) | Scales with iterations ($k$) | Safety- and balance-checked workout programming |

---

## 5. Empirical Benchmark Results

Executed via `python benchmark.py` in deterministic `MOCK` mode:

| Workflow | Evaluated Cases | Primary Metric | Efficiency & Cost |
| :--- | :--- | :--- | :--- |
| `01_Prompt_Chaining` | 4 athlete profiles (goal, weight, level, gender) | **100.0%** Safety Gate & Plan Pass Rate | Avg **`$0.000479`** per plan |
| `02_Routing` | 8 fitness queries across 4 categories | **100.0%** Triage Classification Accuracy | Avg **`$0.000516`** per query |
| `03_Evaluator_Optimizer` | 3 workout design tasks (`target_score=8`, `max_iterations=4`) | **100.0%** Rubric Acceptance Rate | **`3.0`** avg iterations, **`+5.0`** pts avg score gain |

**Aggregate Benchmark Totals:** `15,129` estimated tokens evaluated across all 15 benchmark runs; `$0.020555` estimated total cost (`reports/benchmark_summary.json`).

---

## 6. Verification & Usage

- **Interactive Terminal Menu:** `python main.py`
- **Individual Interactive CLIs:** `python 01_Prompt_Chaining/main.py`, `python 02_Routing/main.py`, `python 03_Evaluator_Optimizer/main.py`
- **Non-Interactive Demos:** `python run_all_demos.py`
- **Automated Test Suite:** `python -m unittest discover -s tests -v`

---

## 7. Conclusion

By structuring fitness AI coaching around **Prompt Chaining**, **Routing**, and **Evaluator-Optimizer**, the system guarantees recovery safety checks for beginners, isolates injury triage from general fitness questions, and iteratively enforces balanced workout programming—all observable through transparent terminal telemetry.
