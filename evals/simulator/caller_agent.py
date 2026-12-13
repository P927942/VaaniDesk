"""LLM-driven simulated caller.

Plays a persona with a goal, talks to the agent turn by turn, and ends the
conversation with [END] once the goal is achieved or clearly impossible.
Its output is phrased like speech-to-text output (no punctuation niceties needed).
"""

from __future__ import annotations

from openai import AsyncOpenAI

from evals.scenario import Scenario

END_TOKEN = "[END]"

LANGUAGE_STYLE = {
    "english": "Speak in Indian English.",
    "hinglish": ("Speak in Hinglish: mix Hindi and English naturally in the same sentence, written in Roman "
                 "script, the way people talk in Indian cities (e.g. 'haan, kal shaam ko 5 baje ho jayega?')."),
}

SYSTEM = """You are role-playing a PATIENT calling a clinic receptionist on the phone. You are NOT the assistant.

Persona: {persona}
Your goal: {goal}
Your name: {name}. Your phone number: {phone}.
{language}

Rules:
- Say only what the caller would say out loud. 1-2 short sentences per turn, like real phone speech.
- Reveal information only when asked or when natural; do not dump all details at once.
- If the receptionist reads back details and asks you to confirm, and they match your goal, say yes clearly.
- If they offer options, pick one that fits your goal.
- When your goal is done (or clearly cannot be done), say a short goodbye and then write {end} at the very end.
- Never write {end} before the receptionist has finished helping you.
"""


class CallerSimulator:
    def __init__(self, client: AsyncOpenAI, model: str, scenario: Scenario):
        self.client = client
        self.model = model
        self.system = SYSTEM.format(
            persona=scenario.persona, goal=scenario.goal, name=scenario.caller.name,
            phone=scenario.caller.phone, language=LANGUAGE_STYLE.get(scenario.language, ""), end=END_TOKEN,
        )
        self.messages: list[dict] = []  # from the caller's point of view

    def hear(self, agent_text: str) -> None:
        self.messages.append({"role": "user", "content": agent_text or "(silence)"})

    async def speak(self) -> tuple[str, bool]:
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": self.system}, *self.messages],
            temperature=0.7,
            max_tokens=80,
        )
        text = (resp.choices[0].message.content or "").strip()
        self.messages.append({"role": "assistant", "content": text})
        done = END_TOKEN in text
        return text.replace(END_TOKEN, "").strip(), done
