import asyncio
from src.agent_graph import build_wordcraft_graph
from src.config import BACKUPS_DIR, MEMORY_FILE, MODEL_PATH, REPORTS_DIR
from src.llm_engine import LocalDory4BChat
from src.mcp_bridge import connect_to_wordcraft
from src.storage import AestheticsMemory, DocumentBackupManager
from src.watcher import CoEditingOrchestrator


async def main() -> None:
    llm = LocalDory4BChat(MODEL_PATH)
    memory = AestheticsMemory(MEMORY_FILE)
    backups = DocumentBackupManager(REPORTS_DIR, BACKUPS_DIR)

    async with connect_to_wordcraft() as tools:
        app = build_wordcraft_graph(llm, tools, memory)
        orchestrator = CoEditingOrchestrator(app, memory, backups)
        await orchestrator.run_interactive_cli()


if __name__ == "__main__":
    asyncio.run(main())
