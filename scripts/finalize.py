"""デモモデルと共有用ソース一式の配布ZIPを生成する開発用スクリプト。"""
import argparse
import json
import shutil
import zipfile
from pathlib import Path
from src.paths import ROOT, MODELS, REPORTS, prepare
from src.main import ensure_initial_model
from src.ai.model import load_model, save_model
from scripts.create_samples import create_samples


# 個人の棋譜や一時ファイル・仮想環境を除き、配布用ZIPに含めるファイルだけを順番に列挙する関数。
def distribution_files(root, archive):
    root = Path(root).resolve()
    archive = Path(archive).resolve()
    excluded = {".venv", ".runtime", ".git", "__pycache__", ".pytest_cache",
                ".mypy_cache", ".ruff_cache", "data", "checkpoints", "reports", ".DS_Store"}
    for folder, directories, names in root.walk():
        relative = folder.relative_to(root)
        if relative.parts == ("assets",):
            excluded_here = {"qt"}
        elif relative.parts == ("records",):
            excluded_here = {"imports", "played"}
        else:
            excluded_here = set()
        directories[:] = sorted(
            name for name in directories
            if name not in excluded and name not in excluded_here and not name.endswith(".app")
        )
        for name in sorted(names):
            path = folder / name
            if name not in excluded and not name.startswith("~$") and path.suffix not in {".pyc", ".pyo"} and path.resolve() != archive and path.is_file():
                yield path


# デモモデルと説明書を整え、共有用のソース一式をZIPファイルへまとめる入口の関数。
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
    archive = outputs / "将棋AI_ソースとモデル.zip"
    count = 0
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as package:
        for path in distribution_files(ROOT, archive):
            package.write(path, Path("将棋AI") / path.relative_to(ROOT))
            count += 1
    print(json.dumps({"desktop": str(ROOT), "source_archive": str(archive), "files": count,
                      "archive_bytes": archive.stat().st_size, "models": [p.name for p in MODELS.glob("*.pt")]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
