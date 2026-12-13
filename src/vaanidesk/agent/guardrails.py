"""Deterministic guardrails that do not trust the LLM alone.

The prompt asks the model to confirm before booking, but prompts are not
guarantees. Here we enforce it in code: state-changing tools are rejected unless
(a) the model sets caller_confirmed=true AND (b) the caller's last utterance is
actually an affirmation. The rejection message goes back to the model, which then
asks the caller to confirm.
"""

from __future__ import annotations

from vaanidesk.turn.text import words

AFFIRM_WORDS = {
    "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "confirm", "confirmed", "correct", "right",
    "perfect", "great", "fine", "please", "proceed", "absolutely", "definitely", "done",
    "haan", "han", "haa", "ji", "theek", "thik", "bilkul", "zaroor", "jarur", "sahi", "kar", "karo",
    "kardo", "chalega",
    "हाँ", "हां", "जी", "ठीक", "बिल्कुल", "ज़रूर", "जरूर", "सही", "करो", "कर", "चलेगा",
}
AFFIRM_PHRASES = ("go ahead", "do it", "book it", "sounds good", "that works", "theek hai", "kar do",
                  "book kar", "ठीक है", "कर दो", "कर दीजिए")
NEGATIONS = {"no", "not", "nope", "don't", "dont", "wait", "nahi", "nahin", "mat", "ruko", "cancel",
             "नहीं", "मत", "रुको"}

CONFIRMATION_REQUIRED = {"book_appointment", "reschedule_appointment", "cancel_appointment"}


def is_affirmative(text: str) -> bool:
    ws = words(text)
    if not ws:
        return False
    lowered = text.lower()
    # "cancel" is negation in a booking context but affirmative when cancelling - handled by caller.
    if any(w in NEGATIONS for w in ws) and not any(p in lowered for p in AFFIRM_PHRASES):
        return False
    return any(w in AFFIRM_WORDS for w in ws) or any(p in lowered for p in AFFIRM_PHRASES)


def check_confirmation(tool_name: str, args: dict, last_user_text: str) -> str | None:
    """Return an error message for the model if the action is not confirmed, else None."""
    if tool_name not in CONFIRMATION_REQUIRED:
        return None
    if not args.get("caller_confirmed"):
        return ("NOT EXECUTED: read the details back to the caller and ask them to confirm. "
                "Call again with caller_confirmed=true only after they say yes.")
    text = last_user_text
    if tool_name == "cancel_appointment":
        # "haan cancel kar do" is a yes here; strip the word cancel before checking negation.
        text = " ".join(w for w in words(text) if w != "cancel")
    if not is_affirmative(text):
        return ("NOT EXECUTED: the caller's last message was not a clear confirmation. "
                "Ask a direct yes/no confirmation question first.")
    return None
