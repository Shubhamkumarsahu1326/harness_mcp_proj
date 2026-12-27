import json
import os
import shutil
import time


class DocumentBackupManager:
    def __init__(self, reports_dir: str, backups_dir: str):
        self.reports_dir = reports_dir
        self.backups_dir = backups_dir

    def _paths(self, filename: str) -> tuple[str, str, str]:
        stem = os.path.splitext(filename)[0]
        live_path = os.path.join(self.reports_dir, filename)
        initial_backup = os.path.join(self.backups_dir, f"{stem}_INITIAL_BACKUP.docx")
        last_backup = os.path.join(self.backups_dir, f"{stem}_LAST_BACKUP.docx")
        return live_path, initial_backup, last_backup

    def create_checkpoints(self, filename: str) -> None:
        live_path, initial_backup, last_backup = self._paths(filename)
        if not os.path.exists(live_path):
            return

        if not os.path.exists(initial_backup):
            shutil.copy2(live_path, initial_backup)
            print(f"[Fallback] Saved untouched START snapshot -> {initial_backup}")

        shutil.copy2(live_path, last_backup)
        print(f"[Fallback] Updated LAST-EDIT snapshot -> {last_backup}")

    def restore(self, filename: str, mode: str = "last") -> tuple[bool, str]:
        live_path, initial_backup, last_backup = self._paths(filename)
        source = initial_backup if mode == "start" else last_backup
        label = "START (untouched original)" if mode == "start" else "LAST-EDIT (previous state)"

        if not os.path.exists(source):
            return False, f"No {label} backup found for '{filename}'."

        shutil.copy2(source, live_path)
        return True, f"Restored '{filename}' from {label} backup. Press Ctrl+R in WordCraft to reload."


class AestheticsMemory:
    def __init__(self, memory_path: str):
        self.memory_path = memory_path
        self.data = self._load()

    def _load(self) -> dict:
        if os.path.exists(self.memory_path):
            try:
                with open(self.memory_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def save(self) -> None:
        with open(self.memory_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)

    def has_profile(self, filename: str) -> bool:
        return filename in self.data

    def set_profile(self, filename: str, profile_summary: str) -> None:
        self.data[filename] = {
            "aesthetics": profile_summary,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.save()

    def get_profile(self, filename: str) -> str:
        entry = self.data.get(filename)
        return entry["aesthetics"] if entry else "No saved profile yet."
