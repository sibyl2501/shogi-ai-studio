"""アプリの起動入口（`python -m src.main`）。

起動の流れ：保存フォルダを用意 → 未学習モデルを用意 → 画面部品を準備 → メイン画面を表示。
"""
import os
import shutil
import sys
from pathlib import Path
from src.paths import ROOT, MODELS, prepare, default_threads


# Mac上でウィンドウを正しく表示するための画面用部品（Qtプラグイン）を準備する関数。
# Qt はウィンドウ表示用の部品（libqcocoa.dylib など）をフォルダから探して読み込みます。
# 仮想環境の場所によっては見つけられず起動に失敗することがあるため、
# プロジェクト内の assets/qt にコピーし、その場所を環境変数で Qt に教えています。
def prepare_platform():
    import PySide6
    source = Path(PySide6.__file__).parent / "Qt/plugins/platforms"
    destination = ROOT / "assets/qt/plugins/platforms"
    destination.mkdir(parents=True, exist_ok=True)
    for path in source.glob("*.dylib"):
        target = destination / path.name
        # 未コピー、またはサイズが違う（PySide6 を更新した）ときだけコピーし直します。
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
    # 幅48・2ブロック・seed42 は初期バージョンの標準設定で、当時は「00_未学習_seed42.pt」という名前でした。
    # すでに持っている人のファイルと名前を合わせるため、この組み合わせだけ古い名前を使い続けています。
    path = MODELS / ("00_未学習_seed42.pt" if (width, blocks, seed) == (48, 2, 42)
                     else f"00_未学習_w{width}_b{blocks}_seed{seed}.pt")
    if not path.exists():
        from src.ai.model import ShogiPolicy, save_model
        # fork_rng：乱数の状態を一時的に切り離し、ここで種を固定してもアプリ全体の乱数に影響しないようにします。
        # 同じ seed なら、誰のMacでも全く同じ初期重みのモデルが作られます。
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
    # 画面関係の部品は、上の準備（Qtプラグインの場所の設定）が終わってから読み込む必要があります。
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
    # app.exec() はウィンドウが閉じられるまで操作を待ち続け、閉じたら終了コードを返します。
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
