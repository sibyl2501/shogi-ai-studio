# 画面と処理をつなぐ中心です。AIの数式はsrc/ai/側にあり、このファイルは操作と状態を管理します。
# 読む順：MainWindow.__init__ → build_* → start_game/on_square/maybe_ai → run_job/read_process。
# Qtはイベント駆動です。connect(関数)は関数を今呼ぶのではなく、通知が来たときの処理を登録します。
# 対局中の短い推論や読込はWorker(QThread)、学習・比較・自己対局はQProcessの別Pythonで動かします。

import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
import cshogi
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QProcess, QProcessEnvironment, QTimer, QRectF, QPointF, QUrl
from PySide6.QtGui import QColor, QPainter, QPen, QFont, QDesktopServices
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QComboBox, QTabWidget, QGroupBox, QFileDialog, QMessageBox,
    QListWidget, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QProgressBar, QCheckBox,
    QSplitter, QSizePolicy, QScrollArea)
from src.paths import ROOT, DB, MODELS, CHECKPOINTS, REPORTS, RECORDS, atomic_json
from src.game.rules import HAND_NAMES, describe_move, export_kif, outcome, declaring_win
from src.game.dataset import import_files, summary, read_kif
from .board import ShogiBoard
from .model_list import model_choices
from .piece import HandPieceButton

# Qt用スタイルシート（見た目の指定）です。Pythonの計算処理ではありません。
STYLE = """
QMainWindow, QWidget { background: #f5f6f7; color: #243347; font-family: 'Hiragino Sans'; font-size: 13px; }
QLabel#brand { font-size: 26px; font-weight: 700; color: #20354a; }
QLabel#subtitle { color: #718092; font-size: 12px; }
QLabel#status { font-size: 16px; font-weight: 600; color: #245d75; padding: 10px; background: #eaf1f4; border-radius: 7px; }
QTabWidget::pane { border: 0; background: #f5f6f7; }
QTabBar::tab { padding: 12px 30px; color: #738092; border-bottom: 3px solid transparent; background: #f5f6f7; font-weight: 600; }
QTabBar::tab:selected { color: #245d75; border-bottom: 3px solid #245d75; }
QGroupBox { background: white; border: 1px solid #e0e5e9; border-radius: 10px; margin-top: 18px; padding: 18px 14px 12px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 14px; padding: 0 5px; }
QGroupBox QWidget { background: transparent; }
QPushButton { border: 1px solid #d4dde4; border-radius: 6px; padding: 8px 12px; background: white; }
QPushButton:hover { background: #edf3f6; border-color: #9cb5c4; }
QPushButton:disabled { color: #a6aeb7; background: #f0f2f4; }
QPushButton#primary { background: #285e76; border: 1px solid #285e76; color: white; font-weight: 600; }
QPushButton#primary:hover { background: #1f4c60; }
QPushButton:checked { background: #d4e5ed; border-color: #6c99b0; }
QComboBox, QSpinBox, QDoubleSpinBox { background: white; border: 1px solid #d5dde4; border-radius: 5px; padding: 7px; min-height: 19px; }
QListWidget, QPlainTextEdit { background: white; border: 1px solid #e0e5e9; border-radius: 6px; padding: 5px; }
QListWidget::item { padding: 5px; }
QListWidget::item:selected { background: #dceaf1; color: #234459; }
QProgressBar { border: 0; border-radius: 5px; background: #e5ebef; min-height: 16px; text-align: center; }
QProgressBar::chunk { background: #76a4b6; border-radius: 5px; }
QToolTip { color: #233347; background: white; border: 1px solid #ccd6df; }

QWidget#gamePage { background: #222621; border-radius: 12px; }
QWidget#gamePage QLabel { background: transparent; color: #e9e0cd; }
QWidget#gamePage QLabel#subtitle { color: #c3bba8; }
QWidget#gamePage QLabel#status { color: #f0e6c9; background: #30382e; }
QWidget#gamePage QLabel#handLabel { color: #d8c8a7; font-weight: 600; }
QWidget#gamePage QWidget#shogiBoard { background: transparent; }
QWidget#gamePage QGroupBox { background: #2b3029; color: #e6d0a4; border-color: #454d42; }
QWidget#gamePage QPushButton, QWidget#gamePage QComboBox {
    background: #383e34; color: #f0e6d2; border-color: #555e50;
}
QWidget#gamePage QPushButton:hover { background: #444d40; border-color: #9caa92; }
QWidget#gamePage QPushButton:disabled { background: #30352d; color: #a39d8d; border-color: #454d42; }
QWidget#gamePage QPushButton#primary { background: #d3b579; color: #262a21; border-color: #e2ca96; }
QWidget#gamePage QPushButton#primary:hover { background: #e1c58c; }
QWidget#gamePage QComboBox QAbstractItemView, QWidget#gamePage QListWidget {
    background: #242923; color: #eee3ca; border-color: #454d42;
    selection-background-color: #495848; selection-color: #fff2d6;
}
QWidget#gamePage QListWidget::item:selected { background: #495848; color: #fff2d6; }
"""


# 別スレッドでfuncを実行し、結果または例外をSignalで画面へ返します。
# 時間のかかる作業をイベントループから外し、完了通知を受けた側で表示を更新します。
class Worker(QThread):
    done = Signal(object)
    error = Signal(str)

    def __init__(self, func):
        super().__init__()
        self.func = func

    def run(self):
        try:
            self.done.emit(self.func())
        except Exception:
            self.error.emit(traceback.format_exc())


# 保存されたhistoryから誤差の折れ線を描きます。描画自体がモデルを学習させるわけではありません。
# 確認用データがないepochはNoneとして扱い、その位置で線を切ります。
class LossChart(QWidget):
    def __init__(self):
        super().__init__()
        self.history = []
        self.setMinimumHeight(220)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(45, 18, self.width() - 70, self.height() - 52)
        p.setPen(QColor("#e0e6eb"))
        for i in range(5):
            y = rect.top() + i * rect.height() / 4
            p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        if not self.history:
            p.setPen(QColor("#8a96a1"))
            p.drawText(rect, Qt.AlignCenter, "学習を実行すると、誤差の変化が表示されます")
            return
        values = [r["train_loss"] for r in self.history]
        validation = [(r.get("validation") or {}).get("loss") for r in self.history]
        maximum = max(values + [v for v in validation if v is not None]) * 1.1 or 1
        p.setPen(QColor("#8593a2"))
        for i in range(5):
            value = maximum * (1 - i / 4)
            p.drawText(QRectF(0, rect.top() + i * rect.height() / 4 - 9, 39, 18), Qt.AlignRight, f"{value:.1f}")
        for series, color in ((values, "#2d738c"), (validation, "#c79656")):
            p.setPen(QPen(QColor(color), 2))
            last = None
            for i, value in enumerate(series):
                if value is None:
                    last = None
                    continue
                point = QPointF(rect.left() + i / max(len(values) - 1, 1) * rect.width(), rect.bottom() - value / maximum * rect.height())
                if last:
                    p.drawLine(last, point)
                p.setBrush(QColor(color))
                p.drawEllipse(point, 3, 3)
                last = point
        p.setPen(QColor("#718092"))
        p.drawText(QRectF(rect.left(), rect.bottom() + 10, rect.width(), 22), Qt.AlignCenter, "学習回数　　青：学習用の誤差　／　茶：確認用の誤差")


def button(text, callback, primary=False):
    widget = QPushButton(text)
    if primary:
        widget.setObjectName("primary")
    widget.clicked.connect(callback)
    return widget


def label(text, wrap=True):
    widget = QLabel(text)
    widget.setWordWrap(wrap)
    return widget


# selfの各属性はクリックと次のクリックの間にも残る、画面全体の状態です。
# boardは対局局面、movesは着手履歴、resultは終局情報、thinkingはAI応答待ちを表します。
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("将棋AI Studio")
        self.resize(1160, 850)
        self.setMinimumSize(960, 730)
        self.workers = set()
        self.process = None
        self.stop_file = None
        self.close_requested = False
        self.job_error = False
        self.job_kind = None
        self.model_info_cache = {}
        self.board = cshogi.Board()
        self.moves = []
        self.move_texts = []
        self.result = None
        self.human_color = 0
        self.game_token = 0
        self.thinking = False
        self.replay_only = False
        self.review_index = 0
        self.selected = self.selected_hand = None
        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(26, 18, 26, 18)
        header = QHBoxLayout()
        titles = QVBoxLayout()
        brand = label("将棋AI Studio")
        brand.setObjectName("brand")
        subtitle = label("棋譜から育てる、私の将棋AI。　すべてこのMacで動作します。")
        subtitle.setObjectName("subtitle")
        titles.addWidget(brand)
        titles.addWidget(subtitle)
        header.addLayout(titles)
        header.addStretch()
        header.addWidget(button("フォルダを開く", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(ROOT)))))
        header.addWidget(button("使い方", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(ROOT / "README.md")))))
        outer.addLayout(header)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.build_game(), "対局")
        self.tabs.addTab(self.build_training(), "学習")
        self.tabs.addTab(self.build_comparison(), "比較・記録")
        self.tabs.addTab(self.build_selfplay(), "自己対局学習")
        outer.addWidget(self.tabs)
        self.setCentralWidget(central)
        self.setStyleSheet(STYLE)
        self.train_source.currentIndexChanged.connect(self.update_structure_info)
        self.self_source.currentIndexChanged.connect(self.update_structure_info)
        self.resume_check.toggled.connect(self.update_structure_info)
        self.refresh_models()
        self.refresh_data()
        self.start_game()

    # 対局タブの部品を作り、盤面クリックをon_squareへ接続します。まだ着手はしません。
    def build_game(self):
        page = QWidget()
        page.setObjectName("gamePage")
        row = QHBoxLayout(page)
        row.setContentsMargins(14, 12, 14, 12)
        row.setSpacing(16)
        left = QVBoxLayout()
        self.opponent_hands = self.build_hands(left, interactive=False)
        self.board_widget = ShogiBoard()
        self.board_widget.setObjectName("shogiBoard")
        self.board_widget.square_clicked.connect(self.on_square)
        left.addWidget(self.board_widget, 1)
        self.my_hands = self.build_hands(left, interactive=True)
        self.turn_label = label("")
        self.turn_label.setObjectName("status")
        left.addWidget(self.turn_label)
        row.addLayout(left, 7)
        right = QVBoxLayout()
        setup = QGroupBox("対局の設定")
        form = QVBoxLayout(setup)
        form.addWidget(label("対局するAI"))
        self.game_model = QComboBox()
        form.addWidget(self.game_model)
        self.game_model_info = label("")
        self.game_model_info.setObjectName("subtitle")
        form.addWidget(self.game_model_info)
        self.game_model.currentIndexChanged.connect(self.update_model_info)
        self.side = QComboBox()
        self.side.addItems(["私が先手", "私が後手"])
        form.addWidget(self.side)
        form.addWidget(button("新しい対局を始める", self.start_game, True))
        actions = QHBoxLayout()
        actions.addWidget(button("投了", self.resign))
        self.declare_button = button("入玉宣言", self.declare)
        actions.addWidget(self.declare_button)
        form.addLayout(actions)
        form.addWidget(label("平手・持ち時間なし。千日手は指し直し。入玉は27点法。512手で手数上限の引き分け。"))
        right.addWidget(setup)
        group = QGroupBox("棋譜")
        record_layout = QVBoxLayout(group)
        self.move_list = QListWidget()
        self.move_list.currentRowChanged.connect(self.review_move)
        record_layout.addWidget(self.move_list, 1)
        nav = QHBoxLayout()
        nav.addWidget(button("◀", lambda: self.set_review(self.review_index - 1)))
        nav.addWidget(button("▶", lambda: self.set_review(self.review_index + 1)))
        nav.addWidget(button("最新局面", lambda: self.set_review(len(self.moves))))
        record_layout.addLayout(nav)
        save_row = QHBoxLayout()
        save_row.addWidget(button("KIF保存", self.save_game))
        save_row.addWidget(button("棋譜を開く", self.open_record))
        record_layout.addLayout(save_row)
        right.addWidget(group, 1)
        row.addLayout(right, 4)
        return page

    def build_hands(self, container, interactive):
        # 持ち駒が0枚でも7種類の枠を確保します。桁数で幅が変わらないよう枠の寸法も固定します。
        layout = QHBoxLayout()
        layout.setSpacing(4)
        hand_label = label(("あなた" if interactive else "相手") + "の持ち駒", False)
        hand_label.setObjectName("handLabel")
        layout.addWidget(hand_label)
        buttons = []
        for hand, name in enumerate(HAND_NAMES):
            piece_button = HandPieceButton(name)
            if interactive:
                piece_button.setCheckable(True)
                piece_button.clicked.connect(lambda checked=False, h=hand: self.select_hand(h))
            layout.addWidget(piece_button)
            buttons.append(piece_button)
        layout.addStretch()
        container.addLayout(layout)
        return buttons

    # 学習設定の入力欄を作ります。開始時に値をJSONへ保存して学習プロセスへ渡します。
    def build_training(self):
        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(0, 12, 0, 0)
        left = QVBoxLayout()
        data = QGroupBox("1　棋譜を読み込む")
        data_layout = QVBoxLayout(data)
        self.data_summary = label("")
        data_layout.addWidget(self.data_summary)
        self.import_button = button("KIFファイルを追加", self.choose_kif, True)
        data_layout.addWidget(self.import_button)
        self.import_folder_button = button("棋譜フォルダを追加", self.choose_kif_folder)
        data_layout.addWidget(self.import_folder_button)
        self.demo_button = button("動作確認用のデモ棋譜を追加", self.import_demo)
        data_layout.addWidget(self.demo_button)
        data_layout.addWidget(label("デモは自動作成した合法手の棋譜です。強さを学ぶための棋譜ではありません。通常は、ご自身で入手した棋譜を追加してください。"))
        left.addWidget(data)
        settings = QGroupBox("2　学習の設定")
        grid = QGridLayout(settings)
        self.train_source = QComboBox()
        grid.addWidget(label("開始する状態"), 0, 0)
        grid.addWidget(self.train_source, 0, 1)
        self.resume_check = QCheckBox("直近の保存状態から再開")
        self.resume_check.toggled.connect(lambda checked: self.train_source.setEnabled(not checked))
        grid.addWidget(self.resume_check, 1, 0, 1, 2)
        config = json.loads((ROOT / "configs/training.json").read_text())
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 10000)
        self.epochs.setValue(config["epochs"])
        self.batch_size = QSpinBox()
        self.batch_size.setRange(1, 256)
        self.batch_size.setValue(config["batch_size"])
        self.learning_rate = QDoubleSpinBox()
        self.learning_rate.setDecimals(5)
        self.learning_rate.setRange(.00001, .1)
        self.learning_rate.setSingleStep(.0001)
        self.learning_rate.setValue(config["learning_rate"])
        self.device = QComboBox()
        self.device.addItem("CPU（標準）", "cpu")
        self.device.addItem("GPU / MPS（利用可能時）", "mps")
        for row_index, (text, widget) in enumerate((("合計の学習回数", self.epochs), ("バッチサイズ", self.batch_size), ("学習率", self.learning_rate), ("実行する装置", self.device)), 2):
            grid.addWidget(label(text), row_index, 0)
            grid.addWidget(widget, row_index, 1)
        grid.addWidget(label("再開時の回数は、前回までを含む合計です。棋譜を増やした場合は、再開ではなく保存モデルから追加学習します。"), 6, 0, 1, 2)
        self.train_button = button("学習を開始", self.start_training, True)
        self.stop_train = button("停止して保存", self.stop_job)
        self.stop_train.setEnabled(False)
        grid.addWidget(self.train_button, 7, 0)
        grid.addWidget(self.stop_train, 7, 1)
        self.train_model_info = label("")
        grid.addWidget(self.train_model_info, 8, 0, 1, 2)
        left.addWidget(settings)
        left.addStretch()
        row.addLayout(left, 5)
        right = QVBoxLayout()
        progress = QGroupBox("3　学習の進み具合")
        progress_layout = QVBoxLayout(progress)
        self.train_status = label("棋譜を追加して、学習を始めてください。")
        self.train_status.setObjectName("status")
        progress_layout.addWidget(self.train_status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        progress_layout.addWidget(self.progress)
        self.chart = LossChart()
        progress_layout.addWidget(self.chart)
        self.train_metrics = label("誤差が小さくなったことと、対局で強くなったことは分けて確認します。")
        progress_layout.addWidget(self.train_metrics)
        right.addWidget(progress)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(1500)
        right.addWidget(self.log, 1)
        row.addLayout(right, 7)
        return page

    # 棋譜の正解率と比較対局の操作欄です。いずれもモデル更新を伴わない確認です。
    def build_comparison(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 12, 0, 0)
        group = QGroupBox("保存したモデルを比べる")
        grid = QGridLayout(group)
        self.compare_a = QComboBox()
        self.compare_b = QComboBox()
        grid.addWidget(label("モデルA（評価するAI）"), 0, 0)
        grid.addWidget(self.compare_a, 1, 0)
        grid.addWidget(label("モデルB（比較相手）"), 0, 1)
        grid.addWidget(self.compare_b, 1, 1)
        self.games = QSpinBox()
        self.games.setRange(2, 100)
        self.games.setSingleStep(2)
        self.games.setValue(6)
        grid.addWidget(label("比較の対局数（偶数）"), 2, 0)
        grid.addWidget(self.games, 2, 1)
        self.test_button = button("未使用の棋譜で正解率を測る", self.start_test)
        self.match_button = button("AI同士の比較対局を始める", self.start_match, True)
        grid.addWidget(self.test_button, 3, 0)
        grid.addWidget(self.match_button, 3, 1)
        self.stop_match = button("比較を停止", self.stop_job)
        self.stop_match.setEnabled(False)
        grid.addWidget(self.stop_match, 4, 1)
        grid.addWidget(label("同じ開始局面から先後を交代して対局します。256手で引き分け。比較対局だけでは学習しません。少数局の勝率は参考値です。"), 5, 0, 1, 2)
        layout.addWidget(group)
        self.comparison_status = label("学習済みモデルと未学習モデルを選んで、変化を確認できます。")
        self.comparison_status.setObjectName("status")
        layout.addWidget(self.comparison_status)
        self.comparison_log = QPlainTextEdit()
        self.comparison_log.setReadOnly(True)
        layout.addWidget(self.comparison_log, 1)
        actions = QHBoxLayout()
        actions.addWidget(button("モデル一覧を更新", self.refresh_models))
        actions.addWidget(button("結果の保存先を開く", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(REPORTS)))))
        actions.addStretch()
        layout.addLayout(actions)
        return page

    # 報酬から学ぶ自己対局の設定欄です。教師あり学習とは異なる更新処理へ接続します。
    def build_selfplay(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        group = QGroupBox("AI同士の対局をモデルに反映する")
        grid = QGridLayout(group)
        self.self_source, self.self_opponent = QComboBox(), QComboBox()
        self.self_generations, self.self_games, self.self_plies = QSpinBox(), QSpinBox(), QSpinBox()
        self.self_generations.setRange(1, 1000)
        self.self_generations.setValue(3)
        self.self_games.setRange(2, 100)
        self.self_games.setSingleStep(2)
        self.self_games.setValue(8)
        self.self_plies.setRange(16, 2048)
        self.self_plies.setValue(512)
        self.self_rate, self.self_temperature = QDoubleSpinBox(), QDoubleSpinBox()
        self.self_rate.setDecimals(6)
        self.self_rate.setRange(0.000001, 0.01)
        self.self_rate.setSingleStep(0.0001)
        self.self_rate.setValue(0.0001)
        self.self_temperature.setRange(0.1, 2.0)
        self.self_temperature.setSingleStep(0.1)
        self.self_temperature.setValue(1.0)
        self.self_device = QComboBox()
        self.self_device.addItem("CPU", "cpu")
        self.self_device.addItem("GPU / MPS", "mps")
        fields = (("開始モデル", self.self_source), ("対戦相手", self.self_opponent),
                  ("世代数（対局→更新の繰り返し）", self.self_generations),
                  ("1世代の対局数（偶数）", self.self_games),
                  ("1局の手数上限", self.self_plies), ("学習率", self.self_rate),
                  ("手の多様性（温度）", self.self_temperature), ("実行装置", self.self_device))
        for index, (text, widget) in enumerate(fields):
            row, column = index // 2, (index % 2) * 2
            grid.addWidget(label(text), row * 2, column, 1, 2)
            grid.addWidget(widget, row * 2 + 1, column, 1, 2)
        self.self_material = QCheckBox("手数上限時は駒の損得を小さな補助報酬にする（勝敗とは別）")
        self.self_material.setChecked(True)
        grid.addWidget(self.self_material, 8, 0, 1, 4)
        self.self_button = button("自己対局と学習を開始", self.start_selfplay, True)
        self.stop_selfplay = button("停止（完了世代は保存済み）", self.stop_job)
        self.stop_selfplay.setEnabled(False)
        grid.addWidget(self.self_button, 9, 0, 1, 2)
        grid.addWidget(self.stop_selfplay, 9, 2, 1, 2)
        layout.addWidget(group)
        layout.addWidget(label("勝敗などの報酬で指し手の選び方を更新します。同じモデル同士の場合は両側を学習し、固定の相手の場合は学習側の先後を交代します。世代ごとに別モデルを保存します。途中停止時は未完了世代の更新を取り消します。"))
        self.self_model_info = label("")
        layout.addWidget(self.self_model_info)
        self.self_status = label("開始モデルを選んでください。棋力の変化は「比較・記録」で確認できます。")
        self.self_status.setObjectName("status")
        layout.addWidget(self.self_status)
        self.self_progress = QProgressBar()
        self.self_progress.setRange(0, 1000)
        layout.addWidget(self.self_progress)
        self.self_log = QPlainTextEdit()
        self.self_log.setReadOnly(True)
        self.self_log.setMaximumBlockCount(1500)
        layout.addWidget(self.self_log, 1)
        return page

    # 画面の値と既定値を合わせて設定ファイルを作り、src.ai.selfplayを別プロセスで起動します。
    def start_selfplay(self):
        from src.ai.selfplay import DEFAULT_CONFIG
        source = self.self_source.currentData()
        if not source:
            return
        if self.self_games.value() % 2:
            QMessageBox.information(self, "対局数", "先後を揃えるため、偶数を指定してください。")
            return
        config = {**DEFAULT_CONFIG, "generations": self.self_generations.value(),
                  "games": self.self_games.value(), "max_plies": self.self_plies.value(),
                  "learning_rate": self.self_rate.value(), "temperature": self.self_temperature.value(),
                  "device": self.self_device.currentData(), "material_reward": self.self_material.isChecked()}
        config_path = REPORTS / "current_selfplay_config.json"
        atomic_json(config_path, config)
        self.self_log.clear()
        self.self_progress.setValue(0)
        self.self_status.setText("自己対局を準備しています…")
        self.run_job("src.ai.selfplay", ["--config", str(config_path), "--from-model", source,
                     "--opponent", self.self_opponent.currentData()], "selfplay")

    # workerを集合で保持し、実行中にPython側の参照がなくならないようにします。完了時に集合から外します。
    def async_work(self, func, done, error=None):
        worker = Worker(func)
        self.workers.add(worker)
        worker.done.connect(done)
        worker.error.connect(error or self.show_error)
        worker.finished.connect(lambda: self.workers.discard(worker))
        worker.start()

    def show_error(self, text):
        (REPORTS / "last_error.log").write_text(text, encoding="utf-8")
        QMessageBox.warning(self, "処理を完了できませんでした", text.strip().splitlines()[-1])

    # 保存モデル一覧を各選択欄へ反映します。更新中は通知を一時停止し、可能なら元の選択を復元します。
    def refresh_models(self):
        from src.main import ensure_initial_model
        initial_path = str(ensure_initial_model())
        choices, replacements = model_choices(MODELS)
        combos = (self.game_model, self.train_source, self.compare_a, self.compare_b,
                  self.self_source, self.self_opponent)
        previous = [combo.currentData() for combo in combos]
        for combo in combos:
            combo.blockSignals(True)
            combo.clear()
        self.game_model.addItem("合法手ランダム（学習なし）", "random")
        self.train_source.addItem("新規：ランダムな初期値から学習", "")
        self.compare_b.addItem("合法手ランダム（学習なし）", "random")
        self.self_opponent.addItem("同じモデル同士（世代ごとに更新）", "self")
        self.self_opponent.addItem("合法手ランダム", "random")
        for path, name in choices:
            for combo in combos:
                # 表示名と実際に読み込むファイルを分け、元の名前はツールチップで確認できます。
                combo.addItem(name, path)
                combo.setItemData(combo.count() - 1, Path(path).name, Qt.ToolTipRole)
        for combo, old_path in zip(combos, previous):
            selected = combo.findData(replacements.get(old_path, old_path))
            if selected >= 0:
                combo.setCurrentIndex(selected)
            elif combo is self.game_model:
                combo.setCurrentIndex(combo.findData(initial_path))
            elif combo is self.self_source and choices:
                latest_path, _ = max(choices, key=lambda choice: Path(choice[0]).stat().st_mtime_ns)
                combo.setCurrentIndex(combo.findData(latest_path))
            combo.blockSignals(False)
        self.update_model_info()
        self.update_structure_info()

    # 重みの要素数をパラメータ数として数えます。パス・更新時刻・サイズを鍵に、同じファイルの再読込を減らします。
    def describe_model(self, path):
        import torch
        path = Path(path)
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        if key not in self.model_info_cache:
            bundle = torch.load(path, map_location="cpu", weights_only=True)
            config = bundle.get("model_config", bundle["config"])
            count = sum(v.numel() for v in bundle["state_dict"].values())
            self.model_info_cache[key] = f"幅{config['width']} / {config['blocks']}ブロック / {count:,}パラメータ"
        return self.model_info_cache[key]

    # 新規学習は設定JSONの構造、再開・追加学習・自己対局は保存モデルの構造を使うことを表示します。
    def update_structure_info(self, *_):
        try:
            config = json.loads((ROOT / "configs/training.json").read_text(encoding="utf-8"))
            requested = f"幅{config['width']} / {config['blocks']}ブロック"
            if self.resume_check.isChecked():
                checkpoints = sorted(CHECKPOINTS.glob("*.latest.pt"), key=lambda p: p.stat().st_mtime)
                train_text = "再開モデル：" + self.describe_model(checkpoints[-1]) if checkpoints else "再開用の保存データがありません。"
            elif self.train_source.currentData():
                train_text = "追加学習モデル：" + self.describe_model(self.train_source.currentData())
            else:
                train_text = f"新規学習：training.jsonの{requested}で作成します。"
            self.train_model_info.setText(train_text + "\n構造の設定変更は新規学習に適用されます。")
            source = self.self_source.currentData()
            self.self_model_info.setText(("開始モデル：" + self.describe_model(source) if source else "開始モデルを選んでください。")
                + f"\ntraining.jsonは{requested}です。自己対局では選択した開始モデルの構造を使います。設定を変えた場合は対応する未学習モデルを選んでください。")
        except Exception as exc:
            self.train_model_info.setText(f"モデル設定の確認：{exc}")
            self.self_model_info.setText(f"モデル設定の確認：{exc}")

    def update_model_info(self):
        path = self.game_model.currentData()
        if path and path != "random":
            try:
                self.game_model_info.setText(self.describe_model(path))
            except Exception as exc:
                self.game_model_info.setText(f"モデルの確認：{exc}")
        else:
            self.game_model_info.setText("合法手をランダムに選びます。")

    def refresh_data(self):
        data = summary()
        splits = data["splits"]
        parts = [f"{name} {splits.get(key, {}).get('games', 0)}局" for key, name in (("train", "学習"), ("validation", "確認"), ("test", "テスト"))]
        self.data_summary.setText(f"登録済み　{data['games']}局 / {data['positions']:,}局面\n" + "　・　".join(parts))

    # 対局の状態を初期化します。game_tokenを進め、前の対局のAI応答を無効にします。
    def start_game(self):
        if self.moves and not self.result and not self.replay_only:
            if QMessageBox.question(self, "新しい対局", "現在の対局を終えて、新しい対局を始めますか？") != QMessageBox.Yes:
                return
        self.game_token += 1
        self.board = cshogi.Board()
        self.moves, self.move_texts = [], []
        self.result = None
        self.human_color = self.side.currentIndex()
        self.active_model = self.game_model.currentData()
        self.active_model_name = self.game_model.currentText()
        self.replay_only = self.thinking = False
        self.review_index = 0
        self.selected = self.selected_hand = None
        self.move_list.clear()
        self.move_list.addItem("開始局面")
        self.update_game()
        self.maybe_ai()

    # 内部の対局状態を盤面・手番表示へ反映します。見直し中の表示局面と進行中の局面を区別します。
    def update_game(self):
        board = self.board
        if self.review_index != len(self.moves):
            board = cshogi.Board()
            for move in self.moves[:self.review_index]:
                board.push_usi(move)
        self.display_board = board
        view = self.board_widget
        view.board = board
        view.flipped = bool(self.human_color)
        view.selected = self.selected
        view.destinations = set()
        if self.review_index == len(self.moves) and not self.result and not self.thinking:
            for move in board.legal_moves:
                if self.selected is not None and not cshogi.move_is_drop(move) and cshogi.move_from(move) == self.selected:
                    view.destinations.add(cshogi.move_to(move))
                if self.selected_hand is not None and cshogi.move_is_drop(move) and cshogi.move_drop_hand_piece(move) == self.selected_hand:
                    view.destinations.add(cshogi.move_to(move))
        view.last_move = None
        if self.review_index:
            last = board.peek()
            view.last_move = {cshogi.move_to(last)}
            if not cshogi.move_is_drop(last):
                view.last_move.add(cshogi.move_from(last))
        view.update()
        self.update_hands(self.opponent_hands, 1 - self.human_color, False)
        self.update_hands(self.my_hands, self.human_color, True)
        if self.review_index != len(self.moves) or self.replay_only:
            status = f"棋譜を確認中　{self.review_index} / {len(self.moves)}手"
        elif self.result:
            winner, reason = self.result
            status = ("先手の勝ち" if winner == 0 else "後手の勝ち" if winner == 1 else "指し直し" if reason == "千日手" else "引き分け") + f"　／　{reason}"
        elif self.thinking:
            status = "AIが考えています…"
        else:
            status = "あなたの手番です" if self.board.turn == self.human_color else "AIの手番です"
            if self.board.is_check():
                status += "　／　王手"
        self.turn_label.setText(status)
        self.declare_button.setEnabled(not self.result and not self.replay_only and self.review_index == len(self.moves) and self.board.turn == self.human_color and declaring_win(self.board))

    def update_hands(self, buttons, color, interactive):
        # 棋譜を見直しているときは表示中の枚数を使います。選べるのは対局中の自分の手番だけです。
        can_select = (interactive and not self.result and not self.thinking and not self.replay_only
                      and self.review_index == len(self.moves) and self.board.turn == self.human_color)
        for hand, count in enumerate(self.display_board.pieces_in_hand[color]):
            piece_button = buttons[hand]
            piece_button.set_count(count)
            piece_button.setChecked(can_select and count > 0 and hand == self.selected_hand)
            piece_button.setEnabled(can_select and count > 0)

    def select_hand(self, hand):
        self.selected = None
        self.selected_hand = None if self.selected_hand == hand else hand
        self.update_game()

    # 選択済みの駒・持ち駒と、クリック先が一致する合法手を探します。成りの選択もここで尋ねます。
    def on_square(self, square):
        if self.result or self.thinking or self.replay_only or self.review_index != len(self.moves) or self.board.turn != self.human_color:
            return
        candidates = []
        for move in self.board.legal_moves:
            if cshogi.move_to(move) != square:
                continue
            if self.selected is not None and not cshogi.move_is_drop(move) and cshogi.move_from(move) == self.selected:
                candidates.append(move)
            if self.selected_hand is not None and cshogi.move_is_drop(move) and cshogi.move_drop_hand_piece(move) == self.selected_hand:
                candidates.append(move)
        if candidates:
            move = candidates[0]
            if len(candidates) == 2:
                answer = QMessageBox.question(self, "成りの選択", "この駒を成りますか？", QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
                if answer == QMessageBox.Cancel:
                    return
                move = next(m for m in candidates if bool(cshogi.move_is_promotion(m)) == (answer == QMessageBox.Yes))
            self.play_move(move)
            self.maybe_ai()
            return
        piece = self.board.pieces[square]
        self.selected = square if piece and (1 if piece & 16 else 0) == self.human_color else None
        self.selected_hand = None
        self.update_game()

    # 合法性を再確認し、着手履歴を追加してboard.pushで盤面を1手進め、終局判定と表示更新を行います。
    def play_move(self, move):
        if not self.board.is_legal(move):
            raise ValueError("不正な着手は実行できません。")
        text = ("▲" if self.board.turn == 0 else "△") + describe_move(self.board, move)
        self.moves.append(cshogi.move_to_usi(move))
        self.move_texts.append(text)
        self.board.push(move)
        self.review_index = len(self.moves)
        self.selected = self.selected_hand = None
        self.move_list.addItem(f"{len(self.moves):3d}　{text}")
        self.move_list.setCurrentRow(len(self.moves))
        self.result = outcome(self.board)
        self.update_game()
        if self.result:
            self.autosave_game()

    # AIの手番なら推論を別スレッドへ渡します。SFENを渡して新しい盤面を作り、画面のboardを共有して書き換えません。
    def maybe_ai(self):
        if self.result or self.replay_only or self.board.turn == self.human_color:
            return
        if declaring_win(self.board):
            self.result = self.board.turn, "入玉宣言（27点法）"
            self.update_game()
            self.autosave_game()
            return
        self.thinking = True
        self.update_game()
        token, sfen, model_path = self.game_token, self.board.sfen(), self.active_model

        def predict():
            from src.ai.predict import Player
            import torch
            torch.set_num_threads(2)
            return Player(model_path).choose(cshogi.Board(sfen), np.random.default_rng(), temperature=.15)

        def done(move):
            # 推論開始後に新しい対局へ切り替わっていたら、古い結果を今の盤面へ指さないよう捨てます。
            if token != self.game_token:
                return
            self.thinking = False
            if move is not None:
                self.play_move(move)
            self.update_game()

        def error(text):
            if token == self.game_token:
                self.thinking = False
                self.update_game()
                self.show_error(text)

        self.async_work(predict, done, error)

    def resign(self):
        if self.result or self.replay_only or self.thinking:
            return
        if QMessageBox.question(self, "投了", "この対局を投了しますか？") != QMessageBox.Yes:
            return
        self.result = 1 - self.human_color, "投了"
        self.update_game()
        self.autosave_game()

    def declare(self):
        if self.board.turn == self.human_color and declaring_win(self.board):
            self.result = self.human_color, "入玉宣言（27点法）"
            self.update_game()
            self.autosave_game()

    def game_names(self):
        return ("あなた", self.active_model_name) if self.human_color == 0 else (self.active_model_name, "あなた")

    def autosave_game(self):
        if self.moves:
            path = RECORDS / "played" / f"対局_{datetime.now():%Y%m%d_%H%M%S_%f}.kif"
            export_kif(path, self.moves, self.game_names(), self.result)

    def save_game(self):
        if not self.moves:
            QMessageBox.information(self, "棋譜の保存", "まだ指し手がありません。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "棋譜を保存", str(RECORDS / "played" / f"対局_{datetime.now():%Y%m%d_%H%M%S}.kif"), "KIF棋譜 (*.kif)")
        if path:
            try:
                export_kif(path, self.moves, self.game_names(), self.result)
                self.statusBar().showMessage(f"保存しました：{path}", 6000)
            except Exception:
                self.show_error(traceback.format_exc())

    # 棋譜を読み、対局操作ではなく閲覧用の状態へ移ります。
    def open_record(self):
        path, _ = QFileDialog.getOpenFileName(self, "棋譜を開く", str(RECORDS), "KIF棋譜 (*.kif *.kifu)")
        if not path:
            return
        if self.moves and not self.result and not self.replay_only and QMessageBox.question(self, "棋譜を開く", "現在の対局を終了して棋譜を開きますか？") != QMessageBox.Yes:
            return
        try:
            _, positions, _, _ = read_kif(path)
            self.game_token += 1
            self.thinking = False
            self.board = cshogi.Board()
            self.moves, self.move_texts = [], []
            self.move_list.clear()
            self.move_list.addItem("開始局面")
            for _, _, usi in positions:
                move = self.board.move_from_usi(usi)
                self.move_texts.append(describe_move(self.board, move))
                self.moves.append(usi)
                self.move_list.addItem(f"{len(self.moves):3d}　{self.move_texts[-1]}")
                self.board.push(move)
            self.replay_only = True
            self.result = None
            self.selected = self.selected_hand = None
            self.set_review(0)
        except Exception:
            self.show_error(traceback.format_exc())

    def review_move(self, index):
        if 0 <= index <= len(self.moves):
            self.review_index = index
            self.selected = self.selected_hand = None
            self.update_game()

    # 手数位置を変えて表示を更新します。見直し位置はreview_index、実際の履歴はmovesです。
    def set_review(self, index):
        index = min(max(0, index), len(self.moves))
        self.move_list.setCurrentRow(index)
        self.review_index = index
        self.update_game()

    def choose_kif(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "学習するKIF棋譜を選択", str(RECORDS), "KIF棋譜 (*.kif *.kifu)")
        self.import_records(paths)

    def choose_kif_folder(self):
        path = QFileDialog.getExistingDirectory(self, "KIF棋譜のフォルダを選択", str(RECORDS))
        if path:
            self.import_records(sorted(p for p in Path(path).rglob("*") if p.suffix.lower() in (".kif", ".kifu")))

    def import_demo(self):
        self.import_records(sorted((RECORDS / "samples").glob("*.kif")))

    # 棋譜取込を非同期で実行し、完了した結果を画面のデータ件数へ反映します。
    def import_records(self, paths):
        if not paths:
            return
        self.set_busy(True)
        self.log.appendPlainText(f"棋譜を検査しています：{len(paths)}ファイル")

        def done(report):
            atomic_json(REPORTS / f"import_{datetime.now():%Y%m%d_%H%M%S_%f}.json", report)
            self.log.appendPlainText(f"追加 {report['added']}局 / {report['positions']}局面、重複 {report['duplicate']}局、エラー {len(report['errors'])}件")
            for error in report["errors"]:
                self.log.appendPlainText(f"除外：{error['file']} — {error['reason']}")
            self.refresh_data()
            self.set_busy(False)

        def error(text):
            self.set_busy(False)
            self.show_error(text)

        self.async_work(lambda: import_files(paths), done, error)

    def set_busy(self, busy):
        for widget in (self.import_button, self.import_folder_button, self.demo_button, self.train_button, self.test_button, self.match_button, self.self_button):
            widget.setEnabled(not busy)

    # 学習条件を保存します。resumeとfrom-modelを分け、同じ中断状態の再開と新データでの追加学習を区別します。
    def start_training(self):
        self.update_structure_info()
        config = json.loads((ROOT / "configs/training.json").read_text())
        config.update(epochs=self.epochs.value(), batch_size=self.batch_size.value(), learning_rate=self.learning_rate.value(), device=self.device.currentData())
        config_path = REPORTS / "current_training_config.json"
        atomic_json(config_path, config)
        arguments = ["--config", str(config_path)]
        if self.resume_check.isChecked():
            paths = sorted(CHECKPOINTS.glob("*.latest.pt"), key=lambda p: p.stat().st_mtime)
            if not paths:
                QMessageBox.information(self, "学習の再開", "再開用の保存データがありません。")
                return
            arguments += ["--resume", str(paths[-1])]
        elif self.train_source.currentData():
            arguments += ["--from-model", self.train_source.currentData()]
        self.chart.history = []
        self.chart.update()
        self.progress.setValue(0)
        self.train_status.setText("学習を準備しています…")
        self.run_job("src.ai.train", arguments, "train")

    def start_test(self):
        path = self.compare_a.currentData()
        if path:
            self.comparison_status.setText("未使用の棋譜で予測を確認しています…")
            self.run_job("src.ai.evaluate", ["--mode", "test", "--model-a", path], "test")

    def start_match(self):
        a, b = self.compare_a.currentData(), self.compare_b.currentData()
        if not a or not b:
            return
        if self.games.value() % 2:
            QMessageBox.information(self, "対局数", "先後を揃えるため、偶数を指定してください。")
            return
        self.comparison_log.clear()
        self.comparison_status.setText("比較対局を準備しています…")
        self.run_job("src.ai.evaluate", ["--mode", "match", "--model-a", a, "--model-b", b, "--games", str(self.games.value())], "match")

    # 同時に複数の学習等が走らないよう確認し、python -m モジュール名で別プロセスを起動します。
    def run_job(self, module, arguments, kind):
        if self.process and self.process.state() != QProcess.NotRunning:
            return
        self.job_kind = kind
        self.job_error = False
        self.stop_file = REPORTS / f".stop_{datetime.now():%Y%m%d_%H%M%S_%f}"
        arguments += ["--stop-file", str(self.stop_file)]
        # UTF-8の日本語は複数バイトです。文字の途中で到着が分かれる可能性があるため、
        # 文字列ではなくバイトで保持し、改行がそろってからdecodeします。
        self.stdout_buffer = b""
        self.stderr_text = ""
        self.process = QProcess(self)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONUNBUFFERED", "1")
        environment.insert("OMP_NUM_THREADS", "2")
        self.process.setProcessEnvironment(environment)
        self.process.setWorkingDirectory(str(ROOT))
        self.process.readyReadStandardOutput.connect(self.read_process)
        self.process.readyReadStandardError.connect(self.read_stderr)
        self.process.finished.connect(self.job_finished)
        self.process.errorOccurred.connect(lambda err: self.process_error(str(err)))
        self.set_busy(True)
        self.stop_train.setEnabled(kind == "train")
        self.stop_match.setEnabled(kind in ("match", "test"))
        self.stop_selfplay.setEnabled(kind == "selfplay")
        self.process.start(sys.executable, ["-m", module, *arguments])

    def read_stderr(self):
        self.stderr_text += bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace")

    # 標準出力は1イベントずつ届くとは限りません。バイト列をため、改行までそろったJSONだけ読みます。
    def read_process(self):
        self.stdout_buffer += bytes(self.process.readAllStandardOutput())
        while b"\n" in self.stdout_buffer:
            line, self.stdout_buffer = self.stdout_buffer.split(b"\n", 1)
            try:
                self.handle_event(json.loads(line.decode("utf-8")))
            except (ValueError, KeyError) as exc:
                self.log.appendPlainText(f"出力の読み込み：{exc}")

    # emit()のevent名によって、進捗バー・誤差グラフ・結果表示を更新します。
    def handle_event(self, event):
        name = event["event"]
        if name.startswith("selfplay_"):
            self.handle_selfplay_event(event)
        elif name == "started":
            self.chart.history = event.get("history", [])
            self.chart.update()
            self.log.appendPlainText(f"学習開始：{event['parameters']:,}パラメータ / {event['device']} / {event['data']['positions']:,}局面")
        elif name == "progress":
            value = ((event["epoch"] - 1) + event["done"] / event["total"]) / event["epochs"]
            self.progress.setValue(int(value * 1000))
            self.train_status.setText(f"学習 {event['epoch']} / {event['epochs']}回　{event['done']:,} / {event['total']:,}局面")
            self.train_metrics.setText(f"学習用の誤差 {event['loss']:.4f}　／　経過 {event['elapsed_seconds']:.0f}秒")
        elif name == "epoch":
            # 途中経過はグラフとログに記録し、選択欄は学習プロセスが終了してから更新します。
            self.chart.history.append(event)
            self.chart.update()
            val = event.get("validation")
            text = f"{event['epoch']}回目：学習誤差 {event['train_loss']:.4f}"
            if val:
                text += f" / 確認誤差 {val['loss']:.4f} / 正解率 {val['top1']:.1%} / 上位3手 {val['top3']:.1%}"
            self.log.appendPlainText(text)
        elif name == "finished":
            self.train_status.setText("停止しました。途中の状態を保存済みです。" if event["stopped"] else "学習が完了しました。対局で試せます。")
            self.log.appendPlainText(f"保存先：{event['checkpoint']}\n経過 {event['elapsed_seconds']:.1f}秒")
            if not event["stopped"]:
                self.progress.setValue(1000)
        elif name == "error":
            self.job_error = True
            target = self.job_status()
            target.setText(event["message"])
            self.log.appendPlainText(event["message"])
            if self.job_kind == "selfplay":
                self.self_log.appendPlainText(event["message"])
        elif name == "match_progress":
            self.comparison_status.setText(f"比較対局 {event['game']} / {event['games']}局　{event['ply']}手目")
        elif name == "game":
            result = {"a": "Aの勝ち", "b": "Bの勝ち", "draw": "引き分け"}[event["result"]]
            self.comparison_log.appendPlainText(f"{event['game']}局目：{result} / {event['reason']} / {event['plies']}手")
        elif name == "evaluation":
            report = event["report"]
            if report["mode"] == "test":
                metrics = report["metrics"]
                self.comparison_status.setText(f"テスト {metrics['positions']:,}局面：正解率 {metrics['top1']:.1%} / 上位3手 {metrics['top3']:.1%}")
                self.comparison_log.appendPlainText(f"予測の誤差：{metrics['loss']:.4f}\n対局単位で分けた未使用棋譜での結果です。棋力とは別の指標です。")
            else:
                rate = f"{report['win_rate']:.1%}" if report["win_rate"] is not None else "—"
                self.comparison_status.setText(f"A：{report['wins']}勝 {report['losses']}敗 {report['draws']}分 / {report['completed']}局 / 勝率 {rate}")
                self.comparison_log.appendPlainText(report["note"])
            self.comparison_log.appendPlainText(f"結果を保存しました：{event['path']}")

    def job_status(self):
        if self.job_kind == "selfplay":
            return self.self_status
        return self.train_status if self.job_kind == "train" else self.comparison_status

    # 自己対局の世代・対局・更新状況を表示し、完了後に保存モデルを選択欄へ反映します。
    def handle_selfplay_event(self, event):
        name = event["event"]
        if name == "selfplay_started":
            self.self_log.appendPlainText(f"開始：{event['parameters']:,}パラメータ / {event['config']['device']}\n棋譜：{event['records']}")
            self.self_log.appendPlainText(f"実際の構造：幅{event['model_config']['width']} / {event['model_config']['blocks']}ブロック")
        elif name == "selfplay_progress":
            self.self_status.setText(f"第{event['generation']} / {event['generations']}世代：対局 {event['game']} / {event['games']}局・{event['ply']}手")
        elif name == "selfplay_game":
            winner = "引き分け" if event["winner"] is None else ("先手勝ち" if event["winner"] == 0 else "後手勝ち")
            self.self_log.appendPlainText(f"第{event['generation']}世代・{event['game']}局：{winner} / {event['reason']} / 先手報酬 {event['black_reward']:+.3f}")
        elif name == "selfplay_update":
            self.self_status.setText(f"第{event['generation']}世代：モデルを更新中 {event['done']:,} / {event['total']:,}局面")
        elif name == "selfplay_generation":
            self.self_log.appendPlainText(f"第{event['generation']}世代：先手{event['black_wins']}勝・後手{event['white_wins']}勝・{event['draws']}分 / 学習{event['positions']:,}局面")
            self.self_log.appendPlainText(f"保存：{event['model']}" if event["updated"] else "報酬のある局面がないため、この世代は更新しませんでした。")
        elif name == "selfplay_finished":
            report = event["report"]
            count = sum(g["updated"] for g in report["generations"])
            text = "停止しました。" if report["stopped"] else "自己対局学習が完了しました。"
            self.self_status.setText(f"{text} {count}世代のモデルを保存 / 完了対局 {len(report['games'])}局")
            self.self_log.appendPlainText(f"記録：{event['path']}\n経過 {report['elapsed_seconds']:.1f}秒")
            if report["latest_model"]:
                self.refresh_models()
                for combo in (self.game_model, self.compare_a, self.self_source):
                    combo.setCurrentIndex(combo.findData(report["latest_model"]))
                previous = self.compare_b.findData(report["from_model"])
                if previous >= 0:
                    self.compare_b.setCurrentIndex(previous)
            if not report["stopped"]:
                self.self_progress.setValue(1000)
            return
        if "generation" in event:
            generations = event.get("generations", self.self_generations.value())
            self.self_progress.setValue(int(1000 * (event["generation"] - (name != "selfplay_generation")) / generations))

    def process_error(self, text):
        self.job_error = True
        self.log.appendPlainText(f"実行エラー：{text}")
        self.job_status().setText(f"実行エラー：{text}")
        if self.process.state() == QProcess.NotRunning:
            self.set_busy(False)

    # 停止用ファイルを作ります。子プロセスが処理の区切りで検出し、保存して終了する協調的な停止です。
    def stop_job(self):
        if self.stop_file:
            self.stop_file.touch()
            self.stop_train.setEnabled(False)
            self.stop_match.setEnabled(False)
            self.stop_selfplay.setEnabled(False)
            target = self.job_status()
            target.setText("現在の処理の区切りで停止します…")

    # 最後の出力を回収し、エラーを記録して操作欄を戻します。プロセス終了と学習成功は同じ意味ではありません。
    def job_finished(self, exit_code, exit_status):
        self.read_process()
        self.read_stderr()
        if exit_code != 0:
            if self.stderr_text:
                (REPORTS / "last_job_error.log").write_text(self.stderr_text, encoding="utf-8")
            if not self.job_error:
                target = self.job_status()
                target.setText("処理を完了できませんでした。記録フォルダのエラー内容を確認してください。")
        self.set_busy(False)
        self.stop_train.setEnabled(False)
        self.stop_match.setEnabled(False)
        self.stop_selfplay.setEnabled(False)
        self.refresh_models()
        if self.stop_file:
            self.stop_file.unlink(missing_ok=True)
        if self.close_requested:
            self.close()

    # 計算中なら終了要求を保留し、保存・スレッドの完了を待ってから閉じます。
    def closeEvent(self, event):
        running = self.process and self.process.state() != QProcess.NotRunning
        if running:
            self.close_requested = True
            self.stop_job()
            event.ignore()
            return
        if self.workers:
            self.game_token += 1
            self.close_requested = True
            QTimer.singleShot(200, self.close)
            event.ignore()
            return
        if self.moves and not self.result and not self.replay_only:
            self.autosave_game()
        event.accept()

