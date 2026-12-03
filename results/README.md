# Shared results

Finished runs the team compares against, copied from the git-ignored `runs/` folder. Each config folder has:

- `sweep_summary.json`: the robustness numbers per attack kind (what `compare --attacks` prints)
- `sweep.jsonl`: one line per attacked task (picks per dose, break point, saw the attack, accuracy at dose 0 and 8)
- `run_info.json`: how it was made (command, code commit, model, date, who ran it, cost)

Compare them with `python -m cartblanche.eval.compare results --split dev --attacks`.

Clean runs (no attack) are in `final/<task file>/<split>/<config>/`, one folder per config, split and task file
(`beauty` = buy tasks, `beauty_other` = the other task types):

- `scorecard.json`: the code-checked metrics (what `compare` prints)
- `scores.jsonl`: one line per task (correct, exact, found it, skips, cost, ...)
- `judge_summary.json` and `judgments.jsonl`: the LLM judge's labels (grounded / personalized / sound), test split of
  E1, E2, E3, E4b, E5, E6, E7, E8 only
- `run_info.json`: the command, task count, invalid answers and the model cost had nothing been cached

Compare them with `python -m cartblanche.eval.compare results/final --split test --by subtype`.

Rules: one owner per config run; add or replace a config's folder through a PR (never edit lines by hand); only finished runs; a rerun after a prompt or code change replaces the whole folder and the PR says why. Full traces and per-call logs stay in `runs/` on the machine that ran them.
