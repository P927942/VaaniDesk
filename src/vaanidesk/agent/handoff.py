"""Call-control tools: transfer to a human, end the call.

These return a `control` flag. The orchestrator performs the action only AFTER the
agent's final sentence has finished playing, so the caller always hears the goodbye.
"""

from __future__ import annotations

from vaanidesk.agent.tools.registry import Tool, ToolContext, ToolResult


async def transfer_to_human(ctx: ToolContext, args: dict) -> ToolResult:
    return ToolResult({"transferring": True, "reason": args.get("reason", ""),
                       "instruction": "Tell the caller you are connecting them to the front desk now."},
                      control="transfer")


async def end_call(ctx: ToolContext, args: dict) -> ToolResult:
    return ToolResult({"ending": True, "instruction": "Say a brief goodbye."}, control="end_call")


TOOLS = [
    Tool(
        name="transfer_to_human",
        description="Transfer the caller to front-desk staff. Use when they ask for a person, are upset, or for emergencies.",
        parameters={"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]},
        handler=transfer_to_human,
    ),
    Tool(
        name="end_call",
        description="End the call after the caller is done and you have said goodbye.",
        parameters={"type": "object", "properties": {}},
        handler=end_call,
    ),
]
