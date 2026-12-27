import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

BASE_DIR = r"C:\Users\ASUS\Desktop\harness_proj"
DORY_MODEL_FOLDER = "Dory-4B"  # <-- Match your exact Dory-4B folder name inside BASE_DIR
MODEL_PATH = os.path.join(BASE_DIR, DORY_MODEL_FOLDER)

WORDCRAFT_CLI = r"C:\Program Files\ArtCraft\WordCraft\wordcraft-cli.exe"
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
BACKUPS_DIR = os.path.join(BASE_DIR, "backups")
MEMORY_FILE = os.path.join(BASE_DIR, "doc_aesthetics.json")

AUTHOR_NAME = "AI Co-Editor"
WATCH_INTERVAL_SEC = 1.5
MAX_TOOL_OUTPUT_CHARS = 16000  # Expanded context window for 4B model
MAX_NEW_TOKENS = 1536
RECURSION_LIMIT = 25

os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(BACKUPS_DIR, exist_ok=True)
