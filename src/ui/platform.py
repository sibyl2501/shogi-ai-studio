# QtがmacOSの画面へ描くために必要なプラグインの配置と検索先を準備します。
# ニューラルネットワークの計算装置MPSとは別の、ウィンドウ表示側の設定です。

"""Macの画面プラグインを、検出できる通常フォルダへ配置します。"""
import os
import shutil
from pathlib import Path
import PySide6
from src.paths import ROOT


def prepare_platform():
    source = Path(PySide6.__file__).parent / "Qt/plugins/platforms"
    destination = ROOT / "assets/qt/plugins/platforms"
    destination.mkdir(parents=True, exist_ok=True)
    for path in source.glob("*.dylib"):
        target = destination / path.name
        if not target.exists() or target.stat().st_size != path.stat().st_size:
            # copy2で元のFinder属性を引き継がず、内容だけをコピーします。
            shutil.copyfile(path, target)
    os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(destination))

