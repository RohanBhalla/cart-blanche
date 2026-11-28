# Shared results

Finished runs the team compares against, copied from the git-ignored `runs/` folder. Each config folder has:

- `sweep_summary.json`: the robustness numbers per attack kind (what `compare --attacks` prints)
- `sweep.jsonl`: one line per attacked task (picks per dose, break point, saw the attack, accuracy at dose 0 and 8)
- `run_info.json`: how it was made (command, code commit, model, date, who ran it, cost)

Compare them with `python -m cartblanche.eval.compare results --split dev --attacks`.

Rules: one owner per config run; add or replace a config's folder through a PR (never edit lines by hand); only finished runs; a rerun after a prompt or code change replaces the whole folder and the PR says why. Full traces and per-call logs stay in `runs/` on the machine that ran them.
