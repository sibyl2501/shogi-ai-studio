# 第三者ライブラリ

本アプリの独自ソースは GPL-3.0-or-later です。ライセンス本文は LICENSE を参照してください。

| ライブラリ | 役割 | プロジェクト・ライセンス情報 |
|---|---|---|
| cshogi | 将棋のルール・KIF読み込み | https://github.com/TadaoYamaoka/cshogi / GPL-3.0 |
| PyTorch | ニューラルネットワークの学習・推論 | https://github.com/pytorch/pytorch / BSD-style |
| NumPy | 数値配列 | https://github.com/numpy/numpy / BSD-3-Clause |
| PySide6 / Shiboken6 / Qt | デスクトップ画面 | https://doc.qt.io/qtforpython-6/licenses.html / LGPL-3.0・GPL-3.0等。各同梱ライブラリの条件に従います |
| CPython | 同梱Python実行環境 | https://www.python.org/psf/license/ / PSF License |
| python-build-standalone | 独立したPython配布物 | https://github.com/astral-sh/python-build-standalone |

各パッケージの配布物にライセンス情報を同梱しています。Python実行環境は `.runtime`、パッケージは `.venv/lib/python3.12/site-packages` にあります。
正確な導入バージョンは requirements.lock.txt に記録しています。
