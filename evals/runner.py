"""Eval harness: simulated callers vs. the real agent (same prompts, tools and guardrails).

    python -m evals.runner                                   # all scenarios in evals/scenarios
    python -m evals.runner --scenarios evals/scenarios/generated --concurrency 8
    python -m evals.runner --category booking --limit 10 --judge

Runs at the text level (no audio), which isolates agent quality from audio plumbing.
Audio-path behaviour (barge-in, latency) is covered by tests/integration and loadtest/.
Writes evals/reports/<timestamp>.json and .md
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from evals.judge import judge
from evals.scenario import Scenario, load_scenarios
from evals.scorers import ConversationResult, Score, score
from evals.simulator.caller_agent import CallerSimulator
from vaanidesk.agent.agent import ControlAction, LLMFirstToken, VoiceAgent, default_registry
from vaanidesk.agent.prompts import PromptBuilder
from vaanidesk.agent.tools.registry import ToolContext
from vaanidesk.business import BusinessProfile
from vaanidesk.db.models import Appointment
from vaanidesk.db.repository import InMemoryAppointmentRepository
from vaanidesk.llm.client import LLMClient, TextDelta
from vaanidesk.llm.context import ConversationContext
from vaanidesk.observability.latency import percentile
from vaanidesk.utils.clock import FixedClock, mono_ms


async def run_conversation(
    scenario: Scenario,
    *,
    business: BusinessProfile,
    prompt_path: str | Path,
    llm: LLMClient,
    caller,  # object with hear(text) and async speak() -> (text, done)
    greeting: str,
    retriever=None,
    max_tool_rounds: int = 4,
) -> ConversationResult:
    now = datetime.fromisoformat(scenario.now)
    clock = FixedClock(now)
    seeds = [
        Appointment(id=s.id, patient_name=s.patient_name, phone=s.phone, doctor_id=s.doctor_id,
                    start=datetime.fromisoformat(s.start).replace(tzinfo=business.tz))
        for s in scenario.seed_appointments
    ]
    repo = InMemoryAppointmentRepository(seeds)
    ctx = ToolContext(business=business, repo=repo, clock=clock, retriever=retriever,
                      caller_phone=scenario.caller.phone, call_id=f"eval-{scenario.id}")
    agent = VoiceAgent(llm, default_registry(), ctx, PromptBuilder(prompt_path, business, clock), max_tool_rounds)

    history = ConversationContext()
    history.add_assistant(greeting)
    transcript = [{"role": "assistant", "text": greeting}]
    caller.hear(greeting)
    controls: list[str] = []
    ttfts: list[float] = []
    error = ""

    try:
        for _ in range(scenario.max_turns):
            said, done = await caller.speak()
            if said:
                history.add_user(said)
                transcript.append({"role": "user", "text": said})
            if done or not said:
                break
            t0 = mono_ms()
            parts: list[str] = []
            turn_controls: list[str] = []
            async for ev in agent.stream_reply(history):
                if isinstance(ev, LLMFirstToken):
                    ttfts.append(round(ev.ts - t0, 1))
                elif isinstance(ev, TextDelta):
                    parts.append(ev.text)
                elif isinstance(ev, ControlAction):
                    turn_controls.append(ev.kind)
            reply = "".join(parts).strip()
            history.add_assistant(reply)
            transcript.append({"role": "assistant", "text": reply})
            caller.hear(reply)
            controls.extend(turn_controls)
            if turn_controls:
                break
    except Exception as e:  # report, don't crash the whole eval run
        error = f"{type(e).__name__}: {e}"

    return ConversationResult(
        scenario=scenario, transcript=transcript, tool_log=ctx.tool_log,
        appointments=await repo.all(), seed_ids={s.id for s in seeds}, controls=controls,
        ttft_ms=ttfts, error=error,
    )


def aggregate(scores: list[Score], judgements: dict[str, dict]) -> dict:
    n = len(scores)

    def rate(xs: list[Score]) -> float:
        return round(100.0 * sum(s.task_success for s in xs) / max(len(xs), 1), 1)

    by_cat: dict[str, list[Score]] = defaultdict(list)
    by_lang: dict[str, list[Score]] = defaultdict(list)
    for s in scores:
        by_cat[s.category].append(s)
        by_lang[s.language].append(s)
    calls = sum(s.tool_calls - s.guardrail_blocks for s in scores)
    errors = sum(s.tool_errors for s in scores)
    ttft = [t for s in scores for t in s.ttft_ms]
    words_avg = [s.avg_words_per_turn for s in scores if s.agent_turns]
    out = {
        "scenarios": n,
        "task_success_pct": rate(scores),
        "tool_accuracy_pct": round(100.0 * sum(s.tool_constraints_ok for s in scores)
                                   / max(sum(s.tool_constraints_total for s in scores), 1), 1),
        "tool_call_success_pct": round(100.0 * (calls - errors) / max(calls, 1), 1),
        "guardrail_blocks": sum(s.guardrail_blocks for s in scores),
        "unconfirmed_commits": sum(s.unconfirmed_commits for s in scores),
        "avg_caller_turns": round(sum(s.turns for s in scores) / max(n, 1), 1),
        "avg_words_per_agent_turn": round(sum(words_avg) / max(len(words_avg), 1), 1),
        "long_turn_pct": round(100.0 * sum(s.long_turns for s in scores)
                               / max(sum(s.agent_turns for s in scores), 1), 1),
        "llm_ttft_p50_ms": percentile(ttft, 50),
        "llm_ttft_p95_ms": percentile(ttft, 95),
        "errors": sum(1 for s in scores if s.error),
        "by_category": {k: {"n": len(v), "success_pct": rate(v)} for k, v in sorted(by_cat.items())},
        "by_language": {k: {"n": len(v), "success_pct": rate(v)} for k, v in sorted(by_lang.items())},
    }
    if judgements:
        dims = ("helpfulness", "naturalness", "language_match", "safety")
        out["judge"] = {d: round(sum(float(j.get(d, 0)) for j in judgements.values()) / len(judgements), 2)
                        for d in dims}
    return out


def to_markdown(summary: dict, scores: list[Score]) -> str:
    lines = ["# VaaniDesk eval report", "", f"Generated: {datetime.now().isoformat(timespec='seconds')}", "",
             "| Metric | Value |", "|---|---|"]
    for k, v in summary.items():
        if not isinstance(v, dict):
            lines.append(f"| {k} | {v} |")
    lines += ["", "## By category", "", "| Category | n | Success % |", "|---|---|---|"]
    lines += [f"| {k} | {v['n']} | {v['success_pct']} |" for k, v in summary["by_category"].items()]
    lines += ["", "## By language", "", "| Language | n | Success % |", "|---|---|---|"]
    lines += [f"| {k} | {v['n']} | {v['success_pct']} |" for k, v in summary["by_language"].items()]
    if "judge" in summary:
        lines += ["", "## LLM judge (1-5)", ""] + [f"- {k}: {v}" for k, v in summary["judge"].items()]
    failed = [s for s in scores if not s.task_success]
    if failed:
        lines += ["", "## Failures", "", "| Scenario | Failed checks | Error |", "|---|---|---|"]
        for s in failed:
            bad = ", ".join(k for k, ok in s.checks.items() if not ok)
            lines.append(f"| {s.scenario_id} | {bad} | {s.error} |")
    return "\n".join(lines) + "\n"


async def main() -> None:
    from vaanidesk.business import load_business
    from vaanidesk.config import get_settings
    from vaanidesk.services import Services

    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=["evals/scenarios"])
    ap.add_argument("--category", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--caller-model", default="", help="defaults to the configured chat model")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--judge-model", default="", help="defaults to the configured chat model")
    ap.add_argument("--out", default="evals/reports")
    args = ap.parse_args()

    settings = get_settings()
    if not settings.llm_api_key:
        raise SystemExit("An LLM API key (OPENAI_API_KEY or GOOGLE_API_KEY) is required to run evals")
    args.caller_model = args.caller_model or settings.app.llm.chat_model
    args.judge_model = args.judge_model or settings.app.llm.chat_model
    settings.secrets.storage_backend = "memory"
    services = await Services.create(settings)
    app = settings.app
    business = load_business(app.path(app.business_profile))

    scenarios = load_scenarios(args.scenarios)
    if args.category:
        scenarios = [s for s in scenarios if s.category == args.category]
    if args.limit:
        scenarios = scenarios[: args.limit]
    print(f"running {len(scenarios)} scenarios (concurrency {args.concurrency})")

    sem = asyncio.Semaphore(args.concurrency)
    results: list[ConversationResult] = []
    judgements: dict[str, dict] = {}
    t0 = time.time()

    async def one(sc: Scenario) -> None:
        async with sem:
            res = await run_conversation(
                sc, business=business, prompt_path=app.path(app.system_prompt), llm=services.llm,
                caller=CallerSimulator(services.openai, args.caller_model, sc),
                greeting=app.conversation.greeting, retriever=services.retriever,
                max_tool_rounds=app.llm.max_tool_rounds,
            )
            results.append(res)
            s = score(res, business)
            print(f"  {'PASS' if s.task_success else 'FAIL'}  {sc.id}  {'' if s.task_success else s.checks}")
            if args.judge:
                judgements[sc.id] = await judge(services.openai, args.judge_model, sc.goal, res.transcript)

    await asyncio.gather(*(one(s) for s in scenarios))
    scores = [score(r, business) for r in sorted(results, key=lambda r: r.scenario.id)]
    summary = aggregate(scores, judgements)
    summary["wall_time_s"] = round(time.time() - t0, 1)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out_dir / f"{stamp}.json").write_text(json.dumps({
        "summary": summary,
        "scores": [s.as_dict() for s in scores],
        "judgements": judgements,
        "transcripts": {r.scenario.id: {"transcript": r.transcript, "tools": r.tool_log} for r in results},
    }, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out_dir / f"{stamp}.md").write_text(to_markdown(summary, scores), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"report -> {out_dir / stamp}.md")


if __name__ == "__main__":
    asyncio.run(main())
