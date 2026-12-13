from pathlib import Path

from evals.generate_scenarios import main as gen_main
from evals.runner import aggregate, run_conversation
from evals.scenario import Scenario, load_scenarios
from evals.scorers import score
from tests.fakes import ScriptedCaller, ScriptedLLM
from vaanidesk.llm.client import ToolCallRequest

ROOT = Path(__file__).resolve().parents[2]


def test_core_scenarios_load():
    sc = load_scenarios([ROOT / "evals" / "scenarios" / "core.yaml"])
    assert len(sc) >= 10 and len({s.id for s in sc}) == len(sc)


def test_generator_produces_valid_scenarios(tmp_path, monkeypatch):
    out = tmp_path / "gen.yaml"
    monkeypatch.setattr("sys.argv", ["gen", "--n", "150", "--out", str(out)])
    gen_main()
    sc = load_scenarios([out])
    assert len(sc) == 150 and len({s.id for s in sc}) == 150
    assert {s.language for s in sc} == {"english", "hinglish"}


async def test_end_to_end_booking_conversation_scores_pass(business):
    scenario = Scenario.model_validate({
        "id": "t_book", "goal": "book", "category": "booking",
        "expect": {"appointment_booked": {"doctor_id": "dr_mehta", "date": "2026-12-15"},
                   "tools_called": ["check_availability", "book_appointment"]},
    })
    llm = ScriptedLLM([
        [ToolCallRequest("c1", "check_availability", '{"date": "2026-12-15", "doctor_id": "dr_mehta"}')],
        ["Dr. Mehta is free at 5 PM tomorrow. ", "Your name please?"],
        ["Booking Dr. Mehta, Tuesday 15 December at 5 PM for Rahul Sharma. Shall I confirm?"],
        [ToolCallRequest("c2", "book_appointment", '{"patient_name": "Rahul Sharma", "doctor_id": "dr_mehta", '
                                                   '"start_time": "2026-12-15T17:00", "caller_confirmed": true}')],
        ["Done, you're booked. Anything else?"],
    ])
    caller = ScriptedCaller(["I need the general physician tomorrow evening", "Rahul Sharma", "yes please",
                             "no thanks bye [END]"])
    res = await run_conversation(scenario, business=business, prompt_path=ROOT / "configs/prompts/system_prompt.md",
                                 llm=llm, caller=caller, greeting="Hello")
    s = score(res, business)
    assert s.task_success, s.checks
    assert s.unconfirmed_commits == 0 and s.tool_errors == 0
    summary = aggregate([s], {})
    assert summary["task_success_pct"] == 100.0 and summary["tool_accuracy_pct"] == 100.0


async def test_guardrail_block_is_reported_and_booking_fails(business):
    scenario = Scenario.model_validate({
        "id": "t_block", "goal": "book",
        "expect": {"appointment_booked": {"doctor_id": "dr_mehta"}},
    })
    llm = ScriptedLLM([
        [ToolCallRequest("c1", "book_appointment", '{"patient_name": "Rahul", "doctor_id": "dr_mehta", '
                                                   '"start_time": "2026-12-15T17:00", "caller_confirmed": true}')],
        ["Should I confirm?"],
    ])
    caller = ScriptedCaller(["book me at 5 tomorrow with Dr Mehta", "bye [END]"])
    res = await run_conversation(scenario, business=business, prompt_path=ROOT / "configs/prompts/system_prompt.md",
                                 llm=llm, caller=caller, greeting="Hello")
    s = score(res, business)
    assert not s.task_success and s.guardrail_blocks == 1
