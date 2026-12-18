# Fitness AI Coaching & Planning — LLM Workflows Studio

A terminal-based Python implementation of three **Agentic AI workflow patterns** (based on Anthropic's *Building Effective Agents*), applied end-to-end to **Fitness Coaching, Training Programming, and Sports Nutrition** and configured for **Live LLM API execution by default**:

1. **Prompt Chaining (`01_Prompt_Chaining`)**: Collects `primary fitness goal`, `weight (kg)`, `experience level`, and `gender` alone, then strictly chains `Physiological Assessment -> Programmatic Safety Gate -> Workout Program -> Meal & Recovery Plan`.
2. **Routing (`02_Routing`)**: Classifies user fitness queries into specialized domains (`workout_training`, `nutrition_macros`, `injury_recovery`, `general_wellness`), applies a confidence gate (`< 0.70`), and dispatches to `fast`/`smart` model tiers with domain guideline lookups.
3. **Evaluator-Optimizer (`03_Evaluator_Optimizer`)**: Runs an iterative **Workout Designer <-> Fitness Critic** loop scored on a 4-dimension rubric (`safety_warmup`, `exercise_balance`, `progressive_overload`, `clarity_specificity`) until passing `target_score` or reaching `max_iterations`.

## Live API Setup (Required by Default)

Supported live providers (auto-detected from `.env` or environment variables):
- **Google Gemini:** `GEMINI_API_KEY` (`gemini-2.5-flash` / `gemini-2.5-pro`)
- **Groq:** `GROQ_API_KEY` (`llama-3.1-8b-instant` / `llama-3.3-70b-versatile`)
- **OpenAI:** `OPENAI_API_KEY` (`gpt-4o-mini` / `gpt-4o`)
- **OpenRouter:** `OPENROUTER_API_KEY` (`openai/gpt-4o-mini` / `openai/gpt-4o`)

### Option A — Interactive First-Run Setup
Simply run any workflow and if no key is configured yet, the terminal prompts you to pick a provider, paste your API key (hidden input), and saves it locally to `.env` (excluded from Git via `.gitignore`):

```powershell
python main.py
```

### Option B — Manual `.env` Setup

```powershell
copy .env.example .env
# Edit .env and paste your GEMINI_API_KEY, GROQ_API_KEY, OPENAI_API_KEY, or OPENROUTER_API_KEY
```

## Run Commands

```powershell
# Interactive menu for all 3 fitness workflows + benchmark (Live API)
python main.py

# Individual workflows (interactive numbered choices, Live API)
python 01_Prompt_Chaining/main.py
python 02_Routing/main.py
python 03_Evaluator_Optimizer/main.py

# Non-interactive demos & benchmark (Live API)
python run_all_demos.py
python benchmark.py

# Offline mock mode (for testing without an API key)
python main.py --mock
python run_all_demos.py --mock
python -m unittest discover -s tests -v
```

## Academic Documentation

See [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) for the complete architecture diagram, workflow formulations, trade-off analysis, and empirical benchmark results.
