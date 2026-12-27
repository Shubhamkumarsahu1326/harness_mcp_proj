import os
from contextlib import asynccontextmanager
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from src.config import AUTHOR_NAME, REPORTS_DIR, WORDCRAFT_CLI


@asynccontextmanager
async def connect_to_wordcraft():
    assert os.path.isfile(WORDCRAFT_CLI), f"WordCraft CLI not found at: {WORDCRAFT_CLI}"

    client = MultiServerMCPClient(
        {
            "wordcraft": {
                "transport": "stdio",
                "command": WORDCRAFT_CLI,
                "args": [
                    "mcp",
                    "--automation-read-root",
                    REPORTS_DIR,
                    "--automation-write-root",
                    REPORTS_DIR,
                    "--author",
                    AUTHOR_NAME,
                ],
                "cwd": os.path.dirname(WORDCRAFT_CLI),
            }
        }
    )
    async with client.session("wordcraft") as session:
        tools = await load_mcp_tools(session)
        print(f"Connected to WordCraft MCP ({len(tools)} tools loaded):")
        for t in tools:
            schema = t.args_schema if isinstance(t.args_schema, dict) else {}
            props = list(schema.get("properties", {}).keys())
            print(f"  * {t.name}({', '.join(props)})")
        yield tools
