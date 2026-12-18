# Workflow 2: Fitness Coaching Router

Classifies incoming fitness queries into four specialized domains (`workout_training`, `nutrition_macros`, `injury_recovery`, `general_wellness`), applies a **confidence gate** (`< 0.70` escalates to the `smart` model tier), attaches evidence-based fitness guidelines, and logs full execution telemetry.

## Run in Terminal

```powershell
# Interactive terminal mode (asks for fitness questions in a loop)
python 02_Routing/main.py

# Non-interactive demo
python 02_Routing/main.py --demo
```
