"""プロジェクトルートと保存先パス・安全なJSON保存・スレッド数設定の管理。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# SHOGI_AI_DATA_HOME 指定時は保存先だけを分離します（自動テスト用）。
STORAGE = Path(os.environ.get("SHOGI_AI_DATA_HOME", str(ROOT)))
RECORDS = STORAGE / "records"
MODELS = STORAGE / "models"
CHECKPOINTS = STORAGE / "checkpoints"
REPORTS = STORAGE / "reports"
DATA = STORAGE / "data"
DB = DATA / "positions.sqlite3"


# 棋譜・モデル・記録などをしまう保存用フォルダをあらかじめ用意する関数。
def prepare():
    for folder in (RECORDS / "played", RECORDS / "samples", MODELS, CHECKPOINTS, REPORTS, DATA):
        folder.mkdir(parents=True, exist_ok=True)


# 保存の途中でアプリが止まってもファイルが壊れないよう、仮ファイルに書いてから本番名へ入れ替える関数。
def atomic_json(path, value):
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


# 設定ファイルからAI計算に使うCPUスレッド数を読み取り、1〜4の範囲に整えて返す関数。
def default_threads():
    import json
    try:
        config = json.loads((ROOT / "configs/training.json").read_text(encoding="utf-8"))
        return max(1, min(int(config.get("threads", 2)), 4))
    except Exception:
        return 2
