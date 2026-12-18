# Workflow 1: Fitness Prompt Chaining (Agentic AI)

Implements **Prompt Chaining** by decomposing personalized fitness planning into a sequence of LLM calls where **each call processes the output of the previous step**, guarded by a deterministic **Programmatic Gate**:

1. **User Inputs (4 fields only):** `primary fitness goal`, `weight (kg)`, `experience level`, and `gender`.
2. **LLM Call 1 (`step1_physiological_assessment`):** Computes maintenance TDEE, goal-adjusted calories, protein/carb/fat grams, hydration, and optimal training split.
3. **Programmatic Safety Gate (`validate_blueprint_gate`):** Enforces safe gender-specific caloric floors, `weight_kg`-scaled protein bounds, and beginner recovery rest-day limits before Step 2 runs.
4. **LLM Call 2 (`step2_workout_program_builder`):** Processes Step 1's validated targets to generate a tailored weekly training program.
5. **LLM Call 3 (`step3_meal_and_recovery_builder`):** Processes Step 2's workout schedule + Step 1's macros to generate a synchronized meal timing, hydration, and recovery plan.

## Run in Terminal

```powershell
# Interactive terminal mode (asks for goal, weight, experience level, gender)
python 01_Prompt_Chaining/main.py

# Non-interactive demo
python 01_Prompt_Chaining/main.py --demo
```
