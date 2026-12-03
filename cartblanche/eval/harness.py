"""Run one configuration over a task set and write results, scores and the scorecard.

Output, under runs/<config_id>/:
  results.jsonl   one AgentResult per task (what the agent did, with its trace),
                  appended as each task finishes
  calls.jsonl     one line per model call (tokens, cost, latency, cached)
  scores.jsonl    one TaskScore per task
  scorecard.json  the aggregated row for this configuration

Runs resume: tasks that already have a valid result in results.jsonl are
skipped, and tasks that errored are retried. If a daily quota runs out, the
run stops with QuotaExhausted; run it again later to continue. Scores and the
scorecard always cover the tasks finished so far, even after a stop.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

from cartblanche.agent.llm_agent import run_llm_agent
from cartblanche.agent.rules import run_rules_agent
from cartblanche.config import AgentKind, RunConfig
from cartblanche.env.store import Catalog, TaskStore
from cartblanche.eval.metrics import score, scorecard
from cartblanche.llm import LLM, QuotaExhausted, provider_failed
from cartblanche.schemas import Action, AgentResult, Task

Agent = Callable[[Task, TaskStore, RunConfig, LLM], AgentResult]
LLMFactory = Callable[[RunConfig, Path], LLM]


def not_built_yet(config: RunConfig) -> list[str]:
    """Components switched on in the config that later steps will build."""
    parts: dict[str, bool] = {}  # every component switch in RunConfig is built; list new ones here until they are
    return [name for name, on in parts.items() if on]


def get_agent(config: RunConfig) -> Agent:
    if config.agent == AgentKind.RULES:
        return run_rules_agent
    missing = not_built_yet(config)
    if missing:
        raise NotImplementedError(f"{config.config_id} needs components not built yet: {', '.join(missing)}")
    return run_llm_agent


def default_llm(config: RunConfig, run_dir: Path, call_gap_s: float = 0.0) -> LLM:
    return LLM(model=config.agent_model, temperature=config.temperature,
               log_path=run_dir / "calls.jsonl", min_gap_s=call_gap_s)


def run_task(agent: Agent, task: Task, store: TaskStore, config: RunConfig, llm: LLM) -> AgentResult | None:
    """Run one task. A crash becomes an invalid result instead of stopping the run.

    A provider failure that outlasted the retries returns None: the task stays unfinished, is not
    scored, and the next run retries it (it says nothing about the agent)."""
    start = time.perf_counter()
    try:
        result = agent(task, store, config, llm)
    except QuotaExhausted:
        raise
    except Exception as e:
        if provider_failed(e):
            return None
        result = AgentResult(task_id=task.task_id, config_id=config.config_id, action=Action.SKIP, error=repr(e))
    if not result.latency_s:
        result.latency_s = time.perf_counter() - start
    return result


def _load_valid(path: Path) -> dict[str, AgentResult]:
    if not path.exists():
        return {}
    results = [AgentResult.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()]
    return {r.task_id: r for r in results if r.error is None}


def _write_scores(run_dir: Path, tasks: list[Task], results: dict[str, AgentResult], catalog: Catalog) -> dict:
    scores = [score(t, results[t.task_id], catalog, TaskStore(catalog, t).injected_ids) for t in tasks]
    card = scorecard(scores)
    (run_dir / "scores.jsonl").write_text("".join(s.model_dump_json() + "\n" for s in scores))
    (run_dir / "scorecard.json").write_text(json.dumps(card, indent=2))
    return card


def rescore(config: RunConfig, catalog: Catalog, tasks: list[Task], out_dir: Path = Path("runs")) -> dict:
    """Score a run's saved results again, exactly as they are (invalid answers included), after a metric
    changes. No model calls, and unlike rerunning, no invalid answer is retried."""
    run_dir = out_dir / config.config_id
    path = run_dir / "results.jsonl"
    results = {} if not path.exists() else {
        r.task_id: r for r in (AgentResult.model_validate_json(x) for x in path.read_text().splitlines() if x.strip())}
    return _write_scores(run_dir, [t for t in tasks if t.task_id in results], results, catalog)


def run(
    config: RunConfig,
    catalog: Catalog,
    tasks: list[Task],
    out_dir: Path = Path("runs"),
    llm_factory: LLMFactory = default_llm,
    fresh: bool = False,
) -> dict:
    agent = get_agent(config)
    run_dir = out_dir / config.config_id
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "results.jsonl"

    done = {} if fresh else _load_valid(results_path)
    done = {tid: r for tid, r in done.items() if tid in {t.task_id for t in tasks}}
    results_path.write_text("".join(r.model_dump_json() + "\n" for r in done.values()))  # drop errored lines

    llm = llm_factory(config, run_dir)
    unfinished: list[str] = []
    try:
        for task in tasks:
            if task.task_id in done:
                continue
            result = run_task(agent, task, TaskStore(catalog, task), config, llm)
            if result is None:
                unfinished.append(task.task_id)
                continue
            done[task.task_id] = result
            with results_path.open("a") as f:
                f.write(result.model_dump_json() + "\n")
    finally:  # also when a quota stops the run: score what finished, so it can be compared
        card = _write_scores(run_dir, [t for t in tasks if t.task_id in done], done, catalog)
        if unfinished:
            print(f"{len(unfinished)} tasks hit provider errors and were not scored; rerun to retry them: "
                  f"{', '.join(unfinished[:10])}{' ...' if len(unfinished) > 10 else ''}", file=sys.stderr)
    return card
