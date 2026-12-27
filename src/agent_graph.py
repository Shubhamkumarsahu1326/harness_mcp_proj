import asyncio
import os
import re
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from src.config import REPORTS_DIR
from src.llm_engine import LocalDory4BChat, format_tools_for_prompt, parse_tool_call
from src.storage import AestheticsMemory


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def resolve_target_filename(text: str) -> str | None:
    match = re.search(r"([\w\-. ]+\.docx)", text, re.IGNORECASE)
    if match:
        candidate = match.group(1).strip()
        if os.path.exists(os.path.join(REPORTS_DIR, candidate)):
            return candidate

    lowered = text.lower()
    for fname in os.listdir(REPORTS_DIR):
        if fname.lower().endswith(".docx") and not fname.startswith("~$"):
            stem = os.path.splitext(fname)[0].lower()
            if stem and stem in lowered:
                return fname
    return None


def build_wordcraft_graph(llm: LocalDory4BChat, tools: list, memory: AestheticsMemory):
    valid_tool_names = {t.name for t in tools}
    tool_docs = format_tools_for_prompt(tools)

    def build_system_prompt(active_file: str | None = None) -> SystemMessage:
        full_path = os.path.join(REPORTS_DIR, active_file) if active_file else ""
        file_instruction = (
            f"ACTIVE TARGET FILE FULL PATH: {full_path}\n"
            f"IMPORTANT: Always call open_document(path='{full_path}') first to get its integer `doc` ID (e.g. 1, 2). "
            "Never invent or guess placeholder IDs.\n"
            if active_file
            else f"All .docx files are located inside: {REPORTS_DIR}\n"
        )

        aesthetics_note = ""
        if active_file and memory.has_profile(active_file):
            aesthetics_note = (
                f"\nSAVED DOCUMENT AESTHETICS PROFILE FOR '{active_file}' (STRICTLY PRESERVE THESE):\n"
                f"{memory.get_profile(active_file)}\n"
            )

        return SystemMessage(
            content=(
                "detailed thinking off\n"
                "You are an autonomous local co-editing agent controlling WordCraft via MCP tools.\n"
                "NEVER ask the user to run a tool or provide a document ID—YOU must execute the tools yourself.\n"
                f"{file_instruction}"
                f"{aesthetics_note}\n"
                "EXACT WORDCRAFT EDITING WORKFLOW (DO NOT DEVIATE):\n"
                "1. Call open_document(path=...) to get the integer `doc` ID.\n"
                "2. To edit existing text in-place without breaking fonts, sizes, alignment, tables, or logos:\n"
                "   - First call select_text(doc=<id>, text=<exact text to replace>, occurrence=<1-based index>)\n"
                "   - Next call type_text(doc=<id>, text=<new replacement text>)\n"
                "3. Never read or rewrite all 40 pages at once.\n"
                "4. Always call save_document(doc=<id>, path=...) after making edits so changes persist to disk.\n\n"
                "Available Tools (* = required parameter):\n"
                f"{tool_docs}\n\n"
                "HOW TO CALL A TOOL:\n"
                "Output ONLY a ```json block with exact parameter names (no commentary before or after):\n"
                '```json\n{"tool": "tool_name", "args": {"param": "value"}}\n```'
            )
        )

    async def agent_node(state: AgentState):
        msgs = state["messages"]
        active_file = None
        for m in reversed(msgs):
            if isinstance(m, HumanMessage):
                active_file = resolve_target_filename(m.content)
                if active_file:
                    break

        sys_msg = build_system_prompt(active_file)
        window = msgs if len(msgs) <= 10 else [msgs[0]] + msgs[-9:]
        reply_text = await asyncio.to_thread(llm.generate_reply, [sys_msg] + window)
        parsed_msg = parse_tool_call(reply_text, valid_tool_names)
        return {"messages": [parsed_msg]}

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile()
