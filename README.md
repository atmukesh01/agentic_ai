# Fitness AI Coaching & Planning — LLM Workflows Studio

A terminal-based, telemetry-instrumented Python implementation of three core **non-agent LLM workflow patterns** (based on Anthropic's *Building Effective Agents* architecture), applied end-to-end to **Fitness Coaching, Training Programming, and Sports Nutrition**:

1. **Prompt Chaining (`01_Prompt_Chaining`)**: Collects `primary fitness goal`, `weight (kg)`, `experience level`, and `gender` alone, then strictly chains `Physiological Assessment -> Programmatic Safety Gate -> Workout Program -> Meal & Recovery Plan`.
2. **Routing (`02_Routing`)**: Classifies user fitness queries into specialized domains (`workout_training`, `nutrition_macros`, `injury_recovery`, `general_wellness`), applies a confidence gate (`< 0.70`), and dispatches to `fast`/`smart` model tiers with domain guideline lookups.
3. **Evaluator-Optimizer (`03_Evaluator_Optimizer`)**: Runs an iterative **Workout Designer <-> Fitness Critic** loop scored on a 4-dimension rubric (`safety_warmup`, `exercise_balance`, `progressive_overload`, `clarity_specificity`) until passing `target_score` or reaching `max_iterations`.

Runs **100% offline in deterministic Mock mode** with zero API keys, and switches automatically to **Live LLM mode** when `OPENAI_API_KEY` is configured.

## Project Structure

```text
LLM_Workflows/
├── 01_Prompt_Chaining/       # Workflow 1: Fitness Blueprint -> Safety Gate -> Split -> Nutrition
├── 02_Routing/               # Workflow 2: Fitness Triage Router + Confidence Gate + Coaches
├── 03_Evaluator_Optimizer/   # Workflow 3: Rubric-Scored Workout Refinement Loop
├── shared/
│   ├── llm_client.py         # Unified Mock/Live OpenAI-compatible client
│   ├── telemetry.py          # ExecutionTrace, token & USD cost accounting
│   └── display.py            # Rich terminal trace & summary renderers
├── docs/
│   └── PROJECT_REPORT.md     # Formal academic report for college project submission
├── reports/                  # Generated JSON & Markdown benchmark reports
├── tests/                    # Automated unittest suite
├── main.py                   # Interactive terminal menu launcher (asks user for inputs)
├── run_all_demos.py          # Non-interactive demo runner for all 3 workflows
├── benchmark.py              # Labeled fitness evaluation & benchmark suite
├── requirements.txt
└── .env.example
```

## Quick Start (Terminal)

### 1. Launch Interactive Terminal Menu (Recommended)

```powershell
python main.py
```

Or run any of the 3 workflows directly in interactive terminal mode (each asks for your fitness inputs):

```powershell
python 01_Prompt_Chaining/main.py
python 02_Routing/main.py
python 03_Evaluator_Optimizer/main.py
```

### 2. Run Non-Interactive Demos, Benchmark & Tests

```powershell
# Run non-interactive demos of all 3 workflows
python run_all_demos.py

# Run empirical fitness benchmark (writes reports/benchmark_summary.json & .md)
python benchmark.py

# Run automated unit tests
python -m unittest discover -s tests -v
```

## Switching to Live LLM Mode (Optional)

1. Copy `.env.example` to `.env`:
   ```powershell
   copy .env.example .env
   ```
2. Add your `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`).
3. Re-run `python main.py` or any workflow script—`LLMClient` switches from `MOCK` to `LIVE` automatically.

## Academic Documentation

See [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) for the complete architecture diagram, workflow formulations, trade-off analysis, and empirical benchmark results.
