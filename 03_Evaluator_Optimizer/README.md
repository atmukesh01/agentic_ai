# Workflow 3: Fitness Evaluator-Optimizer

Refines a personalized workout program in an iterative **Workout Designer <-> Fitness Critic** loop scored across 4 fitness criteria (`safety_warmup`, `exercise_balance`, `progressive_overload`, `clarity_specificity`) until passing `target_score` or reaching `max_iterations`.

## Run in Terminal

```powershell
# Interactive terminal mode (asks for workout request, target score, max iterations)
python 03_Evaluator_Optimizer/main.py

# Non-interactive demo
python 03_Evaluator_Optimizer/main.py --demo
```
