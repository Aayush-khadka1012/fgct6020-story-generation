# Story AI v2.3: culturally grounded short-story generation (5 conditions)

A_markov    Markov-chain baseline (no neural network)
B_llm_plain small instruct LLM, premise only
C_llm_structured  system prompt + setting + literal-reading interpretation
D_plan_and_check  planner (validated: parsed, no Western names, covers the premise) -> writer with constrained decoding
                  (banned words/names) -> best of N attempts chosen by hard checks
E_checked_no_plan same as D without the plan (ablation: isolates what planning adds)

Hard checks (story_violations): once_upon, western_name, truncated, too_short (<140 words), too_long (>300),
forbidden_word, low_coverage (<0.6 of premise keywords), moral_ending. Reported for ALL conditions (n_violations).
Because D/E select on these checks, compare conditions mainly on your blind human ratings.

## Run
python src/run_experiments.py --mock-llm --n 1 --tag mock          # pipeline test (fake text, NOT results)
python src/run_experiments.py                                      # full run -> results_v2_3 (0.5B model)
python src/run_experiments.py --resume                             # continue if it stopped/crashed
python src/run_experiments.py --model Qwen/Qwen2.5-1.5B-Instruct --tag v2_3_1.5B --n 1   # bigger model, slower
python src/analyze_ratings.py results_v2_3                         # after rating

Results are saved story-by-story to results_<tag>/outputs.jsonl, so nothing is lost if the run stops.
