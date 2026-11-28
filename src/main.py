"""アプリの起動入口（`python -m src.main`）。"""
import os
import shutil
import sys
from pathlib import Path
from src.paths import ROOT, MODELS, prepare, default_threads


# Mac上でウィンドウを正しく表示するための画面用部品（Qtプラグイン）を準備する関数。
def prepare_platform():
    import PySide6
    source = Path(PySide6.__file__).parent / "Qt/plugins/platforms"
    destination = ROOT / "assets/qt/plugins/platforms"
    destination.mkdir(parents=True, exist_ok=True)
    for path in source.glob("*.dylib"):
        target = destination / path.name
        if not target.exists() or target.stat().st_size != path.stat().st_size:
            shutil.copyfile(path, target)
    os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(destination))


# まだ何も学習していない「初期状態のAIモデル」が無ければ1つ作成して保存する関数。
def ensure_initial_model(config=None):
    import json
    import torch
    torch.set_num_threads(default_threads())
    config = config if config is not None else json.loads((ROOT / "configs/training.json").read_text(encoding="utf-8"))
    width, blocks, seed = int(config["width"]), int(config["blocks"]), int(config["seed"])
    path = MODELS / ("00_未学習_seed42.pt" if (width, blocks, seed) == (48, 2, 42)
                     else f"00_未学習_w{width}_b{blocks}_seed{seed}.pt")
    if not path.exists():
        from src.ai.model import ShogiPolicy, save_model
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            save_model(path, ShogiPolicy(width=width, blocks=blocks),
                       {"kind": "untrained", "seed": seed, "epoch": 0,
                        "label": f"未学習・幅{width} / {blocks}ブロック / seed{seed}"})
    return path


# フォルダと初期AIを準備してからメイン画面を開き、アプリ終了まで操作を待ち受ける入口の関数。
def main():
    prepare()
    ensure_initial_model()
    prepare_platform()
    from PySide6.QtGui import QFont, QIcon
    from PySide6.QtWidgets import QApplication
    from src.ui.window import MainWindow
    app = QApplication(sys.argv)
    app.setApplicationName("将棋AI Studio")
    app.setOrganizationName("LocalShogi")
    app.setFont(QFont("Hiragino Sans", 12))
    icon = ROOT / "assets/icon.png"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    window = MainWindow()
    window.show()
    window.raise_()
    window.activateWindow()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
