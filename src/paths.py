"""プロジェクトルートと保存先パス・安全なJSON保存・スレッド数設定の管理。"""
import os
from pathlib import Path

# このファイル（src/paths.py）の2階層上 ＝ プロジェクトフォルダの場所です。
ROOT = Path(__file__).resolve().parents[1]
# SHOGI_AI_DATA_HOME 指定時は保存先だけを分離します（自動テスト用）。
# テストが本物の棋譜やモデルを上書きしないよう、環境変数で別フォルダへ逃がせるようにしています。
STORAGE = Path(os.environ.get("SHOGI_AI_DATA_HOME", str(ROOT)))
RECORDS = STORAGE / "records"          # 棋譜（対局の自動保存・デモ・自己対局）
MODELS = STORAGE / "models"            # 学習済みAIモデル（.pt）
CHECKPOINTS = STORAGE / "checkpoints"  # 学習を途中から再開するための「しおり」
REPORTS = STORAGE / "reports"          # 学習・比較の結果やエラー記録（JSON・ログ）
DATA = STORAGE / "data"
DB = DATA / "positions.sqlite3"        # 取り込んだ棋譜の局面データベース
# AI計算に使うCPUスレッド数の上限。Macの他の作業が重くならないよう、多くても4までに抑えます。
MAX_THREADS = 4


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
    # ensure_ascii=False で日本語をそのまま書き、indent=2 で人が開いても読みやすい形にします。
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    # replace は「名前の付け替え」を一瞬で行うため、中途半端な内容のファイルが残りません。
    temporary.replace(path)


# 指定されたスレッド数を 1〜MAX_THREADS の範囲に収めて返す関数（学習・対局・比較で共通に使います）。
def clamp_threads(value):
    return max(1, min(int(value), MAX_THREADS))


# 設定ファイルからAI計算に使うCPUスレッド数を読み取り、1〜4の範囲に整えて返す関数。
def default_threads():
    import json
    try:
        config = json.loads((ROOT / "configs/training.json").read_text(encoding="utf-8"))
        return clamp_threads(config.get("threads", 2))
    except Exception:
        # 設定ファイルが壊れていても起動できるよう、安全な既定値（2）を使います。
        return 2
