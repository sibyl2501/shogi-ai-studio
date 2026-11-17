# 開発時のデモモデル・使い方・配布ZIPを整えるスクリプトです。通常の対局や学習には不要です。
# 作業用フォルダや個人の取込棋譜を配布物へ混ぜないため、除外リストを使います。

"""動作確認済みのデモモデルと、共有用のソース一式を整理します。"""
import argparse
import json
import shutil
import zipfile
from pathlib import Path
from src.paths import ROOT, MODELS, REPORTS, prepare, atomic_json
from src.main import ensure_initial_model
from src.ai.model import load_model, save_model
from scripts.create_samples import create_samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa-root", required=True)
    parser.add_argument("--outputs", required=True)
    args = parser.parse_args()
    qa, outputs = Path(args.qa_root), Path(args.outputs)
    prepare()
    ensure_initial_model()
    create_samples()
    candidates = sorted((qa / "models").glob("*_e0003.pt"))
    if candidates:
        model, metadata = load_model(candidates[-1])
        metadata.update(kind="demo", label="デモ棋譜で学習・動作確認用", source="自動生成した合法手の12局。実戦棋力を保証するモデルではありません。")
        save_model(MODELS / "01_動作確認用_デモ棋譜学習.pt", model, metadata)
    outputs.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "README.md", outputs / "将棋AI_使い方.md")
    qa_report = outputs / "動作確認/画面操作の検証結果.json"
    if qa_report.exists():
        shutil.copy2(qa_report, REPORTS / "demo_verification.json")
    quickstart = """# 将棋AIを使い始める

デスクトップの「将棋AI」フォルダに、ソフト・ソース・専用実行環境を配置済みです。

1. 「将棋AIを起動.command」をダブルクリックします。補助の「将棋AI.app」も利用できます。
2. 「対局」でモデルと先後を選び、「新しい対局を始める」を押します。
3. 自分の棋譜は「学習」→「KIFファイルを追加」で読み込みます。
4. 「新規：ランダムな初期値から学習」を選び、「学習を開始」を押します。
5. 学習後、「対局」で保存されたモデルを選択します。「比較・記録」で未学習モデルとも比べられます。

VS Codeでは「将棋AI.code-workspace」を開いてください。通常起動もソースを直接読むため、編集後はソフトを終了して起動し直すと反映されます。

未学習モデルと、デモ棋譜による学習済みモデルを同梱しています。デモは自動生成した合法手の棋譜であり、強い実戦棋譜を学習したものではありません。
あなたが入手する実戦棋譜では、まだ学習していません。10〜100局は体験の出発点で、棋力は実際の結果を見て判断してください。

「将棋AI_ソースとモデル.zip」はソース・モデル・説明書の控えです。Pythonやライブラリは含みません。すぐに使う場合は、デスクトップに配置済みの一式を使ってください。
フォルダの移動・改名は仮想環境の参照先も変わるため、現在の場所で使ってください。
"""
    (outputs / "将棋AI_はじめに.md").write_text(quickstart, encoding="utf-8")
    archive = outputs / "将棋AI_ソースとモデル.zip"
    excluded = {".venv", ".runtime", "__pycache__", "data", "checkpoints", "reports", ".DS_Store"}
    count = 0
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as package:
        for path in sorted(ROOT.rglob("*")):
            relative = path.relative_to(ROOT)
            if not path.is_file() or any(part in excluded for part in relative.parts):
                continue
            if relative.parts[:2] == ("assets", "qt"):
                continue  # 起動時にインストール済みQtから配置します。
            if relative.parts[:2] in (("records", "imports"), ("records", "played")):
                continue
            package.write(path, Path("将棋AI") / relative)
            count += 1
    print(json.dumps({"desktop": str(ROOT), "source_archive": str(archive), "files": count,
                      "archive_bytes": archive.stat().st_size, "models": [p.name for p in MODELS.glob("*.pt")]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

