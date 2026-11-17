# プロジェクトの場所と、棋譜・モデル・レポートの保存先を一か所で管理します。
# __file__はこのPythonファイルの場所。作業ディレクトリが違っても同じルートを求められます。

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


# parents=Trueで途中の親フォルダも作成、exist_ok=Trueで既存フォルダがあっても続行します。
def prepare():
    for folder in (RECORDS / "imports", RECORDS / "played", RECORDS / "samples", MODELS, CHECKPOINTS, REPORTS, DATA):
        folder.mkdir(parents=True, exist_ok=True)


# JSONへ保存する共通処理。一時名へ書いてからreplaceで本来の名前へ置換します。
# 読み手が書き込み途中のJSONを開く可能性を減らします。停電に対する完全な永続性保証ではありません。
def atomic_json(path, value):
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)

