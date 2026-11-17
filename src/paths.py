import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 自動テストでは保存先だけを分離し、ユーザーの棋譜を変更しません。
STORAGE = Path(os.environ.get("SHOGI_AI_DATA_HOME", str(ROOT)))
RECORDS = STORAGE / "records"
MODELS = STORAGE / "models"
CHECKPOINTS = STORAGE / "checkpoints"
REPORTS = STORAGE / "reports"
DATA = STORAGE / "data"
DB = DATA / "positions.sqlite3"


def prepare():
    for folder in (RECORDS / "imports", RECORDS / "played", RECORDS / "samples", MODELS, CHECKPOINTS, REPORTS, DATA):
        folder.mkdir(parents=True, exist_ok=True)


def atomic_json(path, value):
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
