# アプリの入口です。python -m src.mainで、このモジュールのmain()が実行されます。
# 保存フォルダ → 未学習モデル → Qtの準備 → 画面表示 → イベント待ち、の順に進みます。

"""開発時はプロジェクト直下で `.venv/bin/python -m src.main` を実行。"""
import os
import sys
from pathlib import Path
from src.paths import ROOT, MODELS, prepare


def ensure_initial_model(config=None):
    # 画面を開く前に読み込み、最初の着手時の遅延を避けます。
    import torch
    torch.set_num_threads(2)
    import json
    config = config if config is not None else json.loads((ROOT / "configs/training.json").read_text(encoding="utf-8"))
    width, blocks, seed = int(config["width"]), int(config["blocks"]), int(config["seed"])
    path = MODELS / ("00_未学習_seed42.pt" if (width, blocks, seed) == (48, 2, 42)
                     else f"00_未学習_w{width}_b{blocks}_seed{seed}.pt")
    if not path.exists():
        from src.ai.model import ShogiPolicy, save_model
        # seedをそろえると同じ構造の初期重みを再現できます。未学習でもランダムな重みは存在します。
        # fork_rngはこの範囲の前後で外側の乱数状態を保ち、モデル作成が他の乱数処理へ影響するのを避けます。
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            save_model(path, ShogiPolicy(width=width, blocks=blocks),
                       {"kind": "untrained", "seed": seed, "epoch": 0,
                        "label": f"未学習・幅{width} / {blocks}ブロック / seed{seed}"})
    return path


def main():
    prepare()
    ensure_initial_model()
    from src.ui.platform import prepare_platform
    prepare_platform()
    from PySide6.QtCore import Qt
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
    # Finderからシェル経由で起動した場合にも前面へ表示します。
    window.raise_()
    window.activateWindow()
    # app.exec()はクリックや再描画などを待つQtのイベントループです。
    # ここをAI計算で長く占有すると画面が固まるため、window.pyはスレッドや別プロセスを使います。
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

