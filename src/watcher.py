import asyncio
import os
import time
from langchain_core.messages import BaseMessage, HumanMessage

from src.agent_graph import resolve_target_filename
from src.config import BACKUPS_DIR, MEMORY_FILE, RECURSION_LIMIT, REPORTS_DIR, WATCH_INTERVAL_SEC
from src.docx_comments import clear_comments, extract_comments
from src.storage import AestheticsMemory, DocumentBackupManager


class CoEditingOrchestrator:
    def __init__(self, app, memory: AestheticsMemory, backups: DocumentBackupManager):
        self.app = app
        self.memory = memory
        self.backups = backups
        self.lock = asyncio.Lock()

        self.file_mtimes: dict[str, float] = {}
        self.self_saved_until: dict[str, float] = {}
        self.last_active_doc: str | None = None

        for fname in os.listdir(REPORTS_DIR):
            if fname.lower().endswith(".docx") and not fname.startswith("~$"):
                full_p = os.path.join(REPORTS_DIR, fname)
                self.file_mtimes[fname] = os.path.getmtime(full_p)
                self.last_active_doc = fname

    async def prepare_document(self, filename: str) -> None:
        self.backups.create_checkpoints(filename)

        if not self.memory.has_profile(filename):
            full_path = os.path.join(REPORTS_DIR, filename)
            print(f"[Memory] Inspecting aesthetics & layout of '{filename}' for the first time...")
            scan_prompt = (
                f"Call open_document(path='{full_path}') and then inspect_document(doc=<id>) WITHOUT modifying the file. "
                "Summarize its exact visual aesthetics (fonts, sizes, alignment, tables, logos) in 5 concise bullet points."
            )
            res = await self.app.ainvoke(
                {"messages": [HumanMessage(content=scan_prompt)]},
                config={"recursion_limit": 15},
            )
            summary = res["messages"][-1].content
            self.memory.set_profile(filename, summary)
            print(f"[Memory] Saved aesthetics profile for '{filename}' -> {MEMORY_FILE}\n")

    async def watch_saved_comments(self) -> None:
        while True:
            await asyncio.sleep(WATCH_INTERVAL_SEC)
            try:
                for fname in os.listdir(REPORTS_DIR):
                    if not fname.lower().endswith(".docx") or fname.startswith("~$"):
                        continue
                    full_path = os.path.join(REPORTS_DIR, fname)
                    current_mtime = os.path.getmtime(full_path)

                    if time.time() < self.self_saved_until.get(fname, 0):
                        self.file_mtimes[fname] = current_mtime
                        continue

                    prev_mtime = self.file_mtimes.get(fname)
                    if prev_mtime is None:
                        self.file_mtimes[fname] = current_mtime
                        continue

                    if current_mtime > prev_mtime:
                        self.file_mtimes[fname] = current_mtime
                        self.last_active_doc = fname
                        async with self.lock:
                            comments = extract_comments(full_path)
                            if not comments:
                                continue

                            print(f"\n[Auto-Watcher] Found {len(comments)} comment(s) in '{fname}'! Backing up & applying edits...")
                            await self.prepare_document(fname)

                            # Strip comments from disk BEFORE WordCraft opens/saves so they don't re-trigger
                            handled_ids = {c["id"] for c in comments}
                            clear_comments(full_path, handled_ids)

                            tasks_text = []
                            for idx, c in enumerate(comments, start=1):
                                tasks_text.append(
                                    f"Edit #{idx}:\n"
                                    f"- Exact Anchor Text to Select: {repr(c['anchor_text'])}\n"
                                    f"- Occurrence: {c['occurrence']}\n"
                                    f"- User Comment Instruction: {c['comment']}"
                                )

                            comment_prompt = (
                                f"Target Document Path: {full_path}\n"
                                "Execute these exact steps in order:\n"
                                f"1. Call open_document(path='{full_path}') to get the integer `doc` ID.\n"
                                "2. For EACH edit below, call select_text(doc=<id>, text=<Exact Anchor Text>, occurrence=<Occurrence>) "
                                "and then call type_text(doc=<id>, text=<rewritten replacement text>) to replace the selection in-place "
                                "while preserving all fonts, alignment, indentation, tables, and logos.\n"
                                f"3. Call save_document(doc=<id>, path='{full_path}') once all edits are done.\n\n"
                                + "\n\n".join(tasks_text)
                            )
                            res = await self.app.ainvoke(
                                {"messages": [HumanMessage(content=comment_prompt)]},
                                config={"recursion_limit": RECURSION_LIMIT},
                            )
                            self.self_saved_until[fname] = time.time() + 4.0
                            if os.path.exists(full_path):
                                self.file_mtimes[fname] = os.path.getmtime(full_path)
                            print(
                                f"\n[Auto-Watcher] Done: {res['messages'][-1].content}\n"
                                ">>> Press Ctrl+R in WordCraft Desktop to reload changes! <<<\nYou > ",
                                end="",
                                flush=True,
                            )
            except Exception as e:
                print(f"\n[Auto-Watcher Error]: {e}\nYou > ", end="", flush=True)

    async def run_interactive_cli(self) -> None:
        watcher_task = asyncio.create_task(self.watch_saved_comments())

        print("\n========================================================")
        print("WordCraft Dory-4B Modular Co-Editing Agent Ready!")
        print("1. Highlight text in WordCraft -> Insert Comment -> Ctrl+S")
        print("2. Wait for '[Auto-Watcher] Done' -> Press Ctrl+R in WordCraft")
        print(f"3. Auto-backups saved to: {BACKUPS_DIR}")
        print("4. Fallback commands: 'undo' (last edit) or 'restore start'")
        print("========================================================\n")

        conversation_history: list[BaseMessage] = []

        try:
            while True:
                user_input = (await asyncio.to_thread(input, "You > ")).strip()
                if not user_input or user_input.lower() in {"exit", "quit"}:
                    break

                low = user_input.lower()
                if low in {"undo", "restore last", "rollback"} or low.startswith("restore start") or low.startswith("restore initial"):
                    async with self.lock:
                        target_doc = resolve_target_filename(user_input) or self.last_active_doc
                        if not target_doc:
                            print("\nAgent > Please specify the .docx filename to restore.\n")
                            continue

                        mode = "start" if ("start" in low or "initial" in low) else "last"
                        ok, msg = self.backups.restore(target_doc, mode=mode)
                        if ok:
                            self.self_saved_until[target_doc] = time.time() + 4.0
                            full_p = os.path.join(REPORTS_DIR, target_doc)
                            if os.path.exists(full_p):
                                self.file_mtimes[target_doc] = os.path.getmtime(full_p)
                        print(f"\nAgent > {msg}\n")
                    continue

                async with self.lock:
                    resolved = resolve_target_filename(user_input) or self.last_active_doc
                    if resolved:
                        self.last_active_doc = resolved
                        await self.prepare_document(resolved)
                        full_path = os.path.join(REPORTS_DIR, resolved)
                        enriched_input = f"[Target Document Path: {full_path}]\n{user_input}"
                    else:
                        enriched_input = user_input

                    conversation_history.append(HumanMessage(content=enriched_input))
                    result = await self.app.ainvoke(
                        {"messages": conversation_history},
                        config={"recursion_limit": RECURSION_LIMIT},
                    )
                    conversation_history = result["messages"][-10:]
                    print(f"\nAgent > {conversation_history[-1].content}\n")
        finally:
            watcher_task.cancel()
