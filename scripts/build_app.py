# macOSの.appというフォルダ構造・アイコン・起動用プログラムを作る開発用スクリプトです。
# モデルを学習する処理ではなく、編集したPythonソースを起動しやすくする包装部分です。

"""現在のMac用の起動用.appを作ります。編集後もソースを直接読みます。"""
import os
import plistlib
import subprocess
import tempfile
from pathlib import Path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QColor, QPainter, QImage, QFont, QPen, QPolygonF
from PySide6.QtWidgets import QApplication
from src.paths import ROOT


def main():
    from src.ui.platform import prepare_platform
    prepare_platform()
    app = QApplication.instance() or QApplication([])
    assets = ROOT / "assets"
    assets.mkdir(exist_ok=True)
    image = QImage(1024, 1024, QImage.Format_ARGB32)
    image.fill(Qt.transparent)
    p = QPainter(image)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#22465b"))
    p.drawRoundedRect(QRectF(48, 48, 928, 928), 205, 205)
    p.setPen(QPen(QColor("#406374"), 4))
    for value in range(220, 900, 140):
        p.drawLine(value, 150, value, 875)
        p.drawLine(150, value, 875, value)
    p.setBrush(QColor("#eed7ae"))
    p.setPen(QPen(QColor("#fff2dc"), 7))
    p.drawPolygon(QPolygonF([QPointF(512, 174), QPointF(718, 286), QPointF(778, 804), QPointF(246, 804), QPointF(306, 286)]))
    p.setPen(QColor("#253b47"))
    font = QFont("Hiragino Mincho ProN")
    font.setPixelSize(344)
    font.setBold(True)
    p.setFont(font)
    p.drawText(QRectF(260, 320, 504, 420), Qt.AlignCenter, "将")
    p.end()
    image.save(str(assets / "icon.png"))
    bundle = ROOT / "将棋AI.app"
    executable = bundle / "Contents/MacOS/将棋AI"
    resources = bundle / "Contents/Resources"
    executable.parent.mkdir(parents=True, exist_ok=True)
    resources.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        iconset = Path(folder) / "AppIcon.iconset"
        iconset.mkdir()
        for size in (16, 32, 128, 256, 512):
            for scale in (1, 2):
                name = f"icon_{size}x{size}" + ("@2x" if scale == 2 else "") + ".png"
                image.scaled(size * scale, size * scale, Qt.KeepAspectRatio, Qt.SmoothTransformation).save(str(iconset / name))
        subprocess.run(["/usr/bin/iconutil", "-c", "icns", str(iconset), "-o", str(resources / "AppIcon.icns")], check=True)
    info = {"CFBundleName": "将棋AI", "CFBundleDisplayName": "将棋AI Studio", "CFBundleIdentifier": "local.shogi.ai.studio",
            "CFBundleVersion": "1.0.0", "CFBundleShortVersionString": "1.0.0", "CFBundlePackageType": "APPL",
            "CFBundleExecutable": "将棋AI", "CFBundleIconFile": "AppIcon", "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "14.0", "LSMultipleInstancesProhibited": True}
    (bundle / "Contents/Info.plist").write_bytes(plistlib.dumps(info))
    executable.write_text('''#!/bin/zsh
set -eu
PROJECT_DIR="$(cd -- "$(dirname -- "$0")/../../.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p reports
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/.venv/lib/python3.12/site-packages"
runtime_candidates=("$PROJECT_DIR"/.runtime/cpython-*/bin/python3.12(N))
if (( ${#runtime_candidates} == 0 )); then
  /usr/bin/osascript -e 'display alert "実行環境が見つかりません" message "将棋AIフォルダ全体を元の場所に戻してください。"'
  exit 1
fi
exec "$runtime_candidates[1]" -m src.main >> "$PROJECT_DIR/reports/app.log" 2>&1
''', encoding="utf-8")
    executable.chmod(0o755)
    # 上で作成したシェルの起動ファイルを、launcher.cからコンパイルしたネイティブ実行ファイルで置き換えます。
    # 最終的に.appで動く入口を確認するときは、上のシェル文字列だけでなくlauncher.cを読んでください。
    subprocess.run(["/usr/bin/cc", "-Os", str(ROOT / "scripts/launcher.c"), "-o", str(executable)], check=True)
    for name in ("com.apple.FinderInfo", "com.apple.ResourceFork"):
        subprocess.run(["/usr/bin/xattr", "-dr", name, str(bundle)], capture_output=True)
    # ダブルクリックでの開発用起動。通常の.appと同じソースを読み込みます。
    development = ROOT / "scripts/開発用に起動.command"
    development.write_text('''#!/bin/zsh
set -eu
PROJECT_DIR="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$PROJECT_DIR"
exec "$PROJECT_DIR/.venv/bin/python" -m src.main
''', encoding="utf-8")
    development.chmod(0o755)
    normal = ROOT / "将棋AIを起動.command"
    normal.write_text('''#!/bin/zsh
set -eu
PROJECT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS=2
export PYTHONPATH="$PROJECT_DIR"
exec "$PROJECT_DIR/.venv/bin/python" -m src.main
''', encoding="utf-8")
    normal.chmod(0o755)
    signature = subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", str(bundle)], capture_output=True, text=True)
    if signature.returncode:
        print("補助.appの署名は完了しませんでした。通常の起動ファイルは利用できます。")
        print(signature.stderr)
    print(f"作成しました：{bundle}")
    print("通常起動もソースコードを直接読み込むため、編集後はアプリを終了して起動し直すと反映されます。")


if __name__ == "__main__":
    main()

