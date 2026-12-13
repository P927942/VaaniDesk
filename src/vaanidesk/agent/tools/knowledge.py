"""search_knowledge tool (RAG over the clinic's knowledge base)."""

from __future__ import annotations

from vaanidesk.agent.tools.registry import Tool, ToolContext, ToolResult


async def search_knowledge(ctx: ToolContext, args: dict) -> ToolResult:
    query = (args.get("query") or "").strip()
    if not query:
        return ToolResult({"error": "query required"}, ok=False)
    if ctx.retriever is None:
        return ToolResult({"results": [], "note": "knowledge base unavailable - offer to transfer"}, ok=False)
    hits = await ctx.retriever.search(query)
    if not hits:
        return ToolResult({"results": [], "note": "not found - say you are not sure and offer a transfer"})
    return ToolResult({"results": hits})


TOOL = Tool(
    name="search_knowledge",
    description="Search the clinic knowledge base: services, fees, insurance, parking, policies, preparation instructions.",
    parameters={
        "type": "object",
        "properties": {"query": {"type": "string", "description": "short search query in English"}},
        "required": ["query"],
    },
    handler=search_knowledge,
)
