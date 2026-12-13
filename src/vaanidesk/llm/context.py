"""Conversation history management.

Key responsibility: keep the LLM's memory consistent with what the caller ACTUALLY
heard. If the agent planned to say 3 sentences but was interrupted during the
second, the history must contain only the first sentence plus the part of the
second that played - otherwise the model believes it said things the caller never heard.
"""

from __future__ import annotations

from dataclasses import dataclass, field


def spoken_text(sentences: list[str], played_count: int, partial_fraction: float = 0.0) -> str:
    """Text the caller heard: fully played sentences + a word-proportional slice of the current one."""
    heard = list(sentences[:played_count])
    if played_count < len(sentences) and partial_fraction > 0:
        ws = sentences[played_count].split()
        n = int(len(ws) * min(max(partial_fraction, 0.0), 1.0))
        if n > 0:
            heard.append(" ".join(ws[:n]) + "...")
    return " ".join(heard).strip()


@dataclass
class ConversationContext:
    messages: list[dict] = field(default_factory=list)
    max_messages: int = 40

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_assistant(self, text: str, interrupted: bool = False) -> None:
        if not text and not interrupted:
            return
        content = text if text else ""
        if interrupted:
            content = (content + " [caller interrupted]").strip()
        self.messages.append({"role": "assistant", "content": content})

    def checkpoint(self) -> int:
        return len(self.messages)

    def rollback(self, checkpoint: int) -> list[dict]:
        removed = self.messages[checkpoint:]
        del self.messages[checkpoint:]
        return removed

    def last_user_text(self) -> str:
        for m in reversed(self.messages):
            if m["role"] == "user":
                return m["content"] or ""
        return ""

    def sanitize(self) -> None:
        """Remove an assistant tool_calls message whose tool results never arrived (cancelled mid-tool)."""
        while self.messages:
            last = self.messages[-1]
            if last["role"] == "assistant" and last.get("tool_calls"):
                self.messages.pop()
                continue
            if last["role"] == "tool":
                # verify every tool_call in the preceding assistant msg has a result
                idx = len(self.messages) - 1
                while idx >= 0 and self.messages[idx]["role"] == "tool":
                    idx -= 1
                if idx >= 0 and self.messages[idx].get("tool_calls"):
                    expected = {tc["id"] for tc in self.messages[idx]["tool_calls"]}
                    got = {m["tool_call_id"] for m in self.messages[idx + 1:]}
                    if expected - got:
                        del self.messages[idx:]
                        continue
            break

    def window(self) -> list[dict]:
        """Recent history, never starting on an orphaned tool message."""
        msgs = self.messages[-self.max_messages:]
        while msgs and msgs[0]["role"] == "tool":
            msgs = msgs[1:]
        return msgs
