import pytest

from vaanidesk.agent.guardrails import check_confirmation, is_affirmative
from vaanidesk.llm.context import ConversationContext, spoken_text
from vaanidesk.utils.logging import mask_pii


def test_spoken_text_truncates_to_what_was_heard():
    s = ["Dr. Mehta is free tomorrow.", "She has 4 PM and 5 PM and 6 PM.", "Which one works?"]
    assert spoken_text(s, 1) == "Dr. Mehta is free tomorrow."
    assert spoken_text(s, 1, 0.5) == "Dr. Mehta is free tomorrow. She has 4 PM and..."
    assert spoken_text(s, 3) == " ".join(s)
    assert spoken_text(s, 0) == ""


def test_sanitize_removes_dangling_tool_calls():
    c = ConversationContext()
    c.add_user("book")
    c.messages.append({"role": "assistant", "content": None,
                       "tool_calls": [{"id": "a", "type": "function", "function": {"name": "x", "arguments": "{}"}},
                                      {"id": "b", "type": "function", "function": {"name": "y", "arguments": "{}"}}]})
    c.messages.append({"role": "tool", "tool_call_id": "a", "content": "{}"})
    c.sanitize()  # result for "b" is missing -> whole exchange dropped
    assert c.messages == [{"role": "user", "content": "book"}]


def test_sanitize_keeps_complete_tool_exchange():
    c = ConversationContext()
    c.add_user("book")
    c.messages.append({"role": "assistant", "content": None,
                       "tool_calls": [{"id": "a", "type": "function", "function": {"name": "x", "arguments": "{}"}}]})
    c.messages.append({"role": "tool", "tool_call_id": "a", "content": "{}"})
    c.sanitize()
    assert len(c.messages) == 3


def test_rollback_and_interrupted_marker():
    c = ConversationContext()
    c.add_assistant("Hello")
    cp = c.checkpoint()
    c.add_user("hi")
    assert c.rollback(cp) == [{"role": "user", "content": "hi"}]
    c.add_assistant("Dr. Mehta is", interrupted=True)
    assert c.messages[-1]["content"] == "Dr. Mehta is [caller interrupted]"


@pytest.mark.parametrize("text", ["yes please", "haan ji", "theek hai, book kar do", "हाँ, कर दीजिए", "go ahead"])
def test_affirmative(text):
    assert is_affirmative(text)


@pytest.mark.parametrize("text", ["no", "nahi, wait", "what are the timings", "hmm", ""])
def test_not_affirmative(text):
    assert not is_affirmative(text)


def test_confirmation_guardrail():
    assert check_confirmation("check_availability", {}, "") is None
    assert "NOT EXECUTED" in check_confirmation("book_appointment", {"caller_confirmed": False}, "yes")
    assert "NOT EXECUTED" in check_confirmation("book_appointment", {"caller_confirmed": True}, "what time?")
    assert check_confirmation("book_appointment", {"caller_confirmed": True}, "yes book it") is None
    # "cancel" is not a negation when the action IS cancelling
    assert check_confirmation("cancel_appointment", {"caller_confirmed": True}, "haan cancel kar do") is None


def test_mask_pii_masks_phones_not_numbers():
    assert mask_pii("caller +91 98123 45678 latency 734.5") == "caller *********678 latency 734.5"
