"""メイン画面と各タブ、非同期スレッド（QThread）・学習プロセス（QProcess）の制御。

【画面を固まらせないための2つの仕組み】
- QThread（Worker）：AIの1手の思考や棋譜の取り込みなど、数秒で終わる処理を裏のスレッドで動かします。
- QProcess        ：学習・比較対局・自己対局など、数分〜数時間かかる処理を別のPythonプロセスとして起動します。
                     別プロセスにしておくと、学習中に重くなったりエラーで落ちたりしても画面は巻き込まれません。
                     進み具合は相手プロセスが1行ずつ出力するJSON（train.py の emit）を読み取って表示します。

【Qtの約束ごと】
画面部品（ボタンやラベル）を触ってよいのは、画面のスレッド（メインスレッド）だけです。
裏スレッドの結果は Signal（合図）で画面側へ送り、画面側の関数で表示を更新します。
"""
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path
import cshogi
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QProcess, QProcessEnvironment, QTimer, QRectF, QPointF, QUrl
from PySide6.QtGui import QColor, QPainter, QPen, QDesktopServices
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QComboBox, QTabWidget, QGroupBox, QFileDialog, QMessageBox,
    QListWidget, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QProgressBar, QCheckBox)
from src.paths import ROOT, DB, MODELS, CHECKPOINTS, REPORTS, RECORDS, atomic_json, default_threads
from src.game.rules import HAND_NAMES, describe_move, export_kif, outcome, declaring_win
from src.game.dataset import import_files, summary, read_kif
from src.ai.model import model_choices
from .analysis import AnalysisTab
from .board import ShogiBoard, HandPieceButton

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


# 画面が固まらないよう、数秒かかる処理（AIの1手思考や棋譜取込）を裏のスレッドで実行するクラス。
class Worker(QThread):
    # 裏スレッドから画面側へ結果を届けるための合図。done は成功時の戻り値、error はエラー文を運びます。
    done = Signal(object)
    error = Signal(str)

    # 裏で実行したい関数を受け取って保持する初期化処理。
    def __init__(self, func):
        super().__init__()
        self.func = func

    # 裏スレッドで関数を実行し、完了結果またはエラー文字列を画面側へ送る処理。
    def run(self):
        try:
            self.done.emit(self.func())
        except Exception:
            self.error.emit(traceback.format_exc())


# 学習の回数を重ねるごとに誤差が減っていく様子を折れ線グラフで描く部品。
class LossChart(QWidget):
    # 空の学習履歴を用意してグラフの高さを確保する初期化処理。
    def __init__(self):
        super().__init__()
        self.history = []
        self.setMinimumHeight(220)

    # 学習用の誤差（青）と確認用の誤差（茶）の折れ線を画面へ描く関数。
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
            p.end()
            return
        values = [r["train_loss"] for r in self.history]
        validation = [(r.get("validation") or {}).get("loss") for r in self.history]
        # グラフの縦軸の上限。いちばん大きい誤差より1割高くして、線が上端に張り付かないようにします。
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
        p.end()


# 表示文字とクリック時の動作をセットにしたボタンを手短に作る補助関数。
def button(text, callback, primary=False):
    widget = QPushButton(text)
    if primary:
        widget.setObjectName("primary")
    widget.clicked.connect(callback)
    return widget


# 自動折り返し設定つきのテキスト表示ラベルを手短に作る補助関数。
def label(text, wrap=True):
    widget = QLabel(text)
    widget.setWordWrap(wrap)
    return widget


# アプリ全体の5つのタブ画面・対局状態・裏方ジョブの実行をまとめて管理するメインウィンドウ。
class MainWindow(QMainWindow):
    # ウィンドウ全体と5つのタブを組み立て、モデル一覧やデータ件数を読み込んで最初の対局を始める初期化処理。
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
        self.player_cache = (None, None)  # (モデルファイルの識別情報, 読み込み済みのAI)。同じモデルを毎手読み直さないための記憶
        self.board = cshogi.Board()
        self.moves = []
        self.move_texts = []
        self.result = None
        self.human_color = 0
        self.game_token = 0  # 対局切替時に進め、古いAI推論結果を破棄する整理券番号
        self.thinking = False
        self.replay_only = False  # True のときは「棋譜を開く」で読み込んだ棋譜の閲覧中（指せない）
        self.review_index = 0     # 盤に表示している手数。len(self.moves) と同じなら最新局面を表示中
        self.selected = self.selected_hand = None  # 選択中の盤上の駒のマス番号 / 選択中の持ち駒の種類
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
        self.analysis_tab = AnalysisTab()
        self.tabs.addTab(self.analysis_tab, "棋譜解析")
        outer.addWidget(self.tabs)
        self.setCentralWidget(central)
        self.setStyleSheet(STYLE)
        self.train_source.currentIndexChanged.connect(self.update_structure_info)
        self.self_source.currentIndexChanged.connect(self.update_structure_info)
        self.resume_check.toggled.connect(self.update_structure_info)
        self.refresh_models()
        self.refresh_data()
        self.start_game()

    # 「対局」タブの画面（将棋盤・持ち駒・AI選択・投了ボタン・棋譜リスト）を組み立てる関数。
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

    # 自分または相手の7種類の持ち駒ボタンを横一列に並べて作る関数。
    def build_hands(self, container, interactive):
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

    # 「学習」タブの画面（棋譜の追加ボタン・学習設定・進捗バー・誤差グラフ・ログ欄）を組み立てる関数。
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
        config = json.loads((ROOT / "configs/training.json").read_text(encoding="utf-8"))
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

    # 「比較・記録」タブの画面（テスト正解率の測定と、モデルA対モデルBの比較対局）を組み立てる関数。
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

    # 「自己対局学習」タブの画面（開始モデル・対戦相手・世代数・温度などの設定欄）を組み立てる関数。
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

    # 画面で指定された自己対局の条件を設定ファイルへ保存し、別プロセスで自己対局学習を始める関数。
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

    # 数秒かかる処理をWorkerスレッドで裏実行し、完了したら指定の関数へ結果を渡す関数。
    def async_work(self, func, done, error=None):
        worker = Worker(func)
        self.workers.add(worker)
        worker.done.connect(done)
        worker.error.connect(error or self.show_error)
        worker.finished.connect(lambda: self.workers.discard(worker))
        worker.start()

    # エラーの詳細をログファイルに残しつつ、画面に分かりやすい警告メッセージを表示する関数。
    def show_error(self, text):
        (REPORTS / "last_error.log").write_text(text, encoding="utf-8")
        QMessageBox.warning(self, "処理を完了できませんでした", text.strip().splitlines()[-1])

    # modelsフォルダ内のAI一覧を読み直し、各タブの選択欄を最新の状態へ更新する関数。
    def refresh_models(self):
        from src.main import ensure_initial_model
        initial_path = str(ensure_initial_model())
        choices, replacements = model_choices(MODELS)
        combos = (self.game_model, self.train_source, self.compare_a, self.compare_b,
                  self.self_source, self.self_opponent)
        previous = [combo.currentData() for combo in combos]
        # 選択肢を作り直している間に「選択が変わった」合図が何度も飛ばないよう、一時的に合図を止めます。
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
                combo.addItem(name, path)
                combo.setItemData(combo.count() - 1, Path(path).name, Qt.ToolTipRole)
        # 作り直す前に選んでいたモデルを選び直します。同じ学習のより新しい回があれば、そちらへ自動で切り替えます。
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

    # モデルファイルの幅・ブロック数・パラメータ数を調べ、2回目以降は記憶した値を素早く返す関数。
    def describe_model(self, path):
        import torch
        path = Path(path)
        stat = path.stat()
        # 「パス・更新日時・サイズ」が同じなら中身も同じとみなし、重いファイル読み込みを省きます。
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        if key not in self.model_info_cache:
            bundle = torch.load(path, map_location="cpu", weights_only=True)
            config = bundle.get("model_config", bundle["config"])
            count = sum(v.numel() for v in bundle["state_dict"].values())
            self.model_info_cache[key] = f"幅{config['width']} / {config['blocks']}ブロック / {count:,}パラメータ"
        return self.model_info_cache[key]

    # 学習タブと自己対局タブに「実際に使われるAIの構造とパラメータ数」を表示する関数。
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

    # 対局タブで選ばれているAIの構造説明ラベルを更新する関数。
    def update_model_info(self):
        path = self.game_model.currentData()
        if path and path != "random":
            try:
                self.game_model_info.setText(self.describe_model(path))
            except Exception as exc:
                self.game_model_info.setText(f"モデルの確認：{exc}")
        else:
            self.game_model_info.setText("合法手をランダムに選びます。")

    # データベースに登録済みの棋譜数と局面数を集計し、学習タブの表示を更新する関数。
    def refresh_data(self):
        data = summary()
        splits = data["splits"]
        parts = [f"{name} {splits.get(key, {}).get('games', 0)}局" for key, name in (("train", "学習"), ("validation", "確認"), ("test", "テスト"))]
        self.data_summary.setText(f"登録済み　{data['games']}局 / {data['positions']:,}局面\n" + "　・　".join(parts))

    # 盤面と棋譜リストを初期状態に戻して新しい対局を始め、AIが先手なら最初の一手を考えさせる関数。
    def start_game(self):
        if self.moves and not self.result and not self.replay_only:
            if QMessageBox.question(self, "新しい対局", "現在の対局を終えて、新しい対局を始めますか？") != QMessageBox.Yes:
                return
        # 整理券番号を進めておくと、前の対局でまだ考え中だったAIの答えが届いても無視されます。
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

    # 現在の局面・選択中の駒・移動できるマス・手番メッセージを盤面と画面ラベルへ反映する関数。
    def update_game(self):
        board = self.board
        # 過去の手数を振り返っているときは、初期局面からその手数まで指し直した盤面を表示します。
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
        # 選択中の駒（または持ち駒）で行ける合法なマスを集め、盤上に緑色で表示します。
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

    # 持ち駒ボタンの枚数表示と、今クリックで選べる状態かどうかを更新する関数。
    def update_hands(self, buttons, color, interactive):
        can_select = (interactive and not self.result and not self.thinking and not self.replay_only
                      and self.review_index == len(self.moves) and self.board.turn == self.human_color)
        for hand, count in enumerate(self.display_board.pieces_in_hand[color]):
            piece_button = buttons[hand]
            piece_button.set_count(count)
            piece_button.setChecked(can_select and count > 0 and hand == self.selected_hand)
            piece_button.setEnabled(can_select and count > 0)

    # 自分の持ち駒ボタンが押されたときに、打つ駒の選択・選択解除を切り替える関数。
    def select_hand(self, hand):
        self.selected = None
        self.selected_hand = None if self.selected_hand == hand else hand
        self.update_game()

    # 将棋盤のマスがクリックされたときに、駒の選択または移動（成りの確認を含む）を行う関数。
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
            # 同じ移動元・移動先で候補が2つある ＝ 「成る」と「成らない」の両方が合法なので、人に選んでもらいます。
            # （行き所のない駒のように成るしかない場合は候補が1つなので、確認せずに成ります。）
            if len(candidates) == 2:
                answer = QMessageBox.question(self, "成りの選択", "この駒を成りますか？", QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
                if answer == QMessageBox.Cancel:
                    return
                move = next(m for m in candidates if bool(cshogi.move_is_promotion(m)) == (answer == QMessageBox.Yes))
            self.play_move(move)
            self.maybe_ai()
            return
        # 指し手にならないマスがクリックされたときは、自分の駒なら「選択」、それ以外なら選択解除にします。
        # piece & 16 が立っていれば後手の駒です。
        piece = self.board.pieces[square]
        self.selected = square if piece and (1 if piece & 16 else 0) == self.human_color else None
        self.selected_hand = None
        self.update_game()

    # 決まった1手を盤面に反映して棋譜リストへ追加し、終局していれば棋譜を自動保存する関数。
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

    # 対局中に毎回ファイルを読み直さなくて済むよう、一度読み込んだAIプレイヤーを記憶して返す関数。
    def get_player(self, model_path):
        from src.ai.predict import Player
        if not model_path or str(model_path) == "random":
            key = ("random", 0, 0)
        else:
            stat = Path(model_path).stat()
            key = (str(model_path), stat.st_mtime_ns, stat.st_size)
        if self.player_cache[0] != key:
            self.player_cache = (key, Player(model_path))
        return self.player_cache[1]

    # AIの手番になったとき、今の盤面メモを裏スレッドへ渡してAIに次の一手を考えさせる関数。
    def maybe_ai(self):
        if self.result or self.replay_only or self.board.turn == self.human_color:
            return
        if declaring_win(self.board):
            self.result = self.board.turn, "入玉宣言（27点法）"
            self.update_game()
            self.autosave_game()
            return
        # AIの読み込み（とその記憶 player_cache の書き換え）は画面のスレッドで先に済ませます。
        # 裏スレッドで行うと、思考中に新しい対局を始めたとき、2つのスレッドが同時に記憶を書き換える恐れがあるためです。
        try:
            player = self.get_player(self.active_model)
        except Exception:
            self.show_error(traceback.format_exc())
            return
        self.thinking = True
        self.update_game()
        # 裏スレッドには「盤面そのもの」ではなく SFEN 文字列（盤面のコピー）を渡し、画面側の盤面と干渉しないようにします。
        token, sfen = self.game_token, self.board.sfen()

        # 裏スレッドでAIモデルを動かし、指す手を1つ選んで返す内部関数。
        def predict():
            import torch
            torch.set_num_threads(default_threads())
            # 温度0.15：ほぼ最善手を選びつつ、毎局まったく同じ指し方にならない程度に少しだけばらつかせます。
            return player.choose(cshogi.Board(sfen), np.random.default_rng(), temperature=.15)

        # AIが選んだ手を受け取り、同じ対局が続いている場合だけ盤面へ指す内部関数。
        def done(move):
            if token != self.game_token:
                return
            self.thinking = False
            if move is not None:
                self.play_move(move)
            self.update_game()

        # AI思考中にエラーが起きたときに思考中表示を解除して警告を出す内部関数。
        def error(text):
            if token == self.game_token:
                self.thinking = False
                self.update_game()
                self.show_error(text)

        self.async_work(predict, done, error)

    # 確認ダイアログを出したうえで人間の負け（投了）として対局を終了し、棋譜を保存する関数。
    def resign(self):
        if self.result or self.replay_only or self.thinking:
            return
        if QMessageBox.question(self, "投了", "この対局を投了しますか？") != QMessageBox.Yes:
            return
        self.result = 1 - self.human_color, "投了"
        self.update_game()
        self.autosave_game()

    # 入玉条件を満たしているときに人間の「入玉宣言勝ち」として対局を終了する関数。
    def declare(self):
        if self.board.turn == self.human_color and declaring_win(self.board):
            self.result = self.human_color, "入玉宣言（27点法）"
            self.update_game()
            self.autosave_game()

    # KIF棋譜に記録する先手・後手の対局者名の組を返す関数。
    def game_names(self):
        return ("あなた", self.active_model_name) if self.human_color == 0 else (self.active_model_name, "あなた")

    # 終局時やアプリ終了時に、ここまでの対局棋譜を records/played フォルダへ自動保存する関数。
    def autosave_game(self):
        if self.moves:
            path = RECORDS / "played" / f"対局_{datetime.now():%Y%m%d_%H%M%S_%f}.kif"
            export_kif(path, self.moves, self.game_names(), self.result)

    # 保存先を選んで、現在までの対局棋譜を任意の場所へKIFファイルとして保存する関数。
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

    # 保存済みのKIF棋譜ファイルを対局タブへ読み込み、1手ずつ振り返れる閲覧モードに切り替える関数。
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
                text = ("▲" if self.board.turn == 0 else "△") + describe_move(self.board, move)
                self.move_texts.append(text)
                self.moves.append(usi)
                self.move_list.addItem(f"{len(self.moves):3d}　{text}")
                self.board.push(move)
            self.replay_only = True
            self.result = None
            self.selected = self.selected_hand = None
            self.set_review(0)
        except Exception:
            self.show_error(traceback.format_exc())

    # 棋譜リストの行が選ばれたときに、その手数の盤面を表示する関数。
    def review_move(self, index):
        if 0 <= index <= len(self.moves):
            self.review_index = index
            self.selected = self.selected_hand = None
            self.update_game()

    # 「◀ / ▶ / 最新局面」ボタンから指定手数へ移動し、二重更新を防ぎながら盤面を切り替える関数。
    def set_review(self, index):
        index = min(max(0, index), len(self.moves))
        # リストの選択を変えると review_move も呼ばれて二重に描き直されるため、合図を一時的に止めます。
        self.move_list.blockSignals(True)
        self.move_list.setCurrentRow(index)
        self.move_list.blockSignals(False)
        self.review_index = index
        self.selected = self.selected_hand = None
        self.update_game()

    # ファイル選択画面でKIF棋譜（複数選択可）を選び、学習用データベースへの取り込みを始める関数。
    def choose_kif(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "学習するKIF棋譜を選択", str(RECORDS), "KIF棋譜 (*.kif *.kifu)")
        self.import_records(paths)

    # 選んだフォルダの中にあるすべてのKIF棋譜を探し出し、まとめて取り込みを始める関数。
    def choose_kif_folder(self):
        path = QFileDialog.getExistingDirectory(self, "KIF棋譜のフォルダを選択", str(RECORDS))
        if path:
            self.import_records(sorted(p for p in Path(path).rglob("*") if p.suffix.lower() in (".kif", ".kifu")))

    # 操作確認用のデモ棋譜をデータベースへ取り込む関数。
    def import_demo(self):
        self.import_records(sorted((RECORDS / "samples").glob("*.kif")))

    # 選ばれたKIFファイル群を裏スレッドで検査・DB登録し、追加や重複の件数をログへ表示する関数。
    def import_records(self, paths):
        if not paths:
            return
        self.set_busy(True)
        self.log.appendPlainText(f"棋譜を検査しています：{len(paths)}ファイル")

        # 取り込み完了後に件数やエラー理由を画面へ表示する内部関数。
        def done(report):
            atomic_json(REPORTS / f"import_{datetime.now():%Y%m%d_%H%M%S_%f}.json", report)
            self.log.appendPlainText(f"追加 {report['added']}局 / {report['positions']}局面、重複 {report['duplicate']}局、エラー {len(report['errors'])}件")
            for error in report["errors"]:
                self.log.appendPlainText(f"除外：{error['file']} — {error['reason']}")
            self.refresh_data()
            self.set_busy(False)

        # 取り込み中に予期せぬエラーが起きたときにボタンを戻して警告を出す内部関数。
        def error(text):
            self.set_busy(False)
            self.show_error(text)

        self.async_work(lambda: import_files(paths), done, error)

    # 学習や取込の実行中に、他の開始ボタンが重複して押されないよう有効・無効を切り替える関数。
    def set_busy(self, busy):
        for widget in (self.import_button, self.import_folder_button, self.demo_button, self.train_button, self.test_button, self.match_button, self.self_button):
            widget.setEnabled(not busy)

    # 画面の学習設定（新規・追加学習・中断再開）を保存し、別プロセスで教師あり学習を始める関数。
    def start_training(self):
        self.update_structure_info()
        config = json.loads((ROOT / "configs/training.json").read_text(encoding="utf-8"))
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

    # 選んだモデルAに対して、未使用のテスト用棋譜で予測正解率を測る別プロセスを起動する関数。
    def start_test(self):
        path = self.compare_a.currentData()
        if path:
            self.comparison_status.setText("未使用の棋譜で予測を確認しています…")
            self.run_job("src.ai.evaluate", ["--mode", "test", "--model-a", path], "test")

    # モデルAとモデルBを指定局数だけ戦わせる比較対局プロセスを起動する関数。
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

    # 学習・テスト・比較・自己対局のPythonモジュールを、画面とは別の独立プロセス（QProcess）で起動する関数。
    def run_job(self, module, arguments, kind):
        if self.process and self.process.state() != QProcess.NotRunning:
            return
        self.job_kind = kind
        self.job_error = False
        # 停止の合図は「このファイルが作られたら止まる」という約束で伝えます（別プロセスへ確実に届く簡単な方法）。
        self.stop_file = REPORTS / f".stop_{datetime.now():%Y%m%d_%H%M%S_%f}"
        arguments += ["--stop-file", str(self.stop_file)]
        self.stdout_buffer = b""
        self.stderr_text = ""
        self.process = QProcess(self)
        environment = QProcessEnvironment.systemEnvironment()
        # PYTHONUNBUFFERED：出力をためずにすぐ送らせ、進み具合が遅れずに画面へ届くようにします。
        environment.insert("PYTHONUNBUFFERED", "1")
        environment.insert("OMP_NUM_THREADS", str(default_threads()))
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
        # sys.executable ＝ 今このアプリを動かしている Python。同じ仮想環境のまま別プロセスを起動できます。
        self.process.start(sys.executable, ["-m", module, *arguments])

    # 別プロセスから出たエラー出力を受け取って記録用にためておく関数。
    def read_stderr(self):
        self.stderr_text += bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace")

    # 別プロセスから届く出力を改行ごとに区切り、1行ずつのJSON連絡として読み取る関数（文字分断防止）。
    def read_process(self):
        # 出力は途中で区切られて届くことがある（日本語の1文字が2回に分かれることも）ため、
        # 改行が来るまでためておき、1行そろったものから順に JSON として読みます。
        self.stdout_buffer += bytes(self.process.readAllStandardOutput())
        while b"\n" in self.stdout_buffer:
            line, self.stdout_buffer = self.stdout_buffer.split(b"\n", 1)
            try:
                self.handle_event(json.loads(line.decode("utf-8")))
            except (ValueError, KeyError) as exc:
                self.log.appendPlainText(f"出力の読み込み：{exc}")

    # 別プロセスから届いた進捗や完了の連絡に応じて、進捗バー・誤差グラフ・ログ欄を更新する関数。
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
        elif name == "evaluation_stopped":
            self.comparison_status.setText("テスト評価を停止しました。")
            self.comparison_log.appendPlainText("テスト評価を途中で停止しました。")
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

    # 現在実行中の処理（学習・比較・自己対局）に対応するステータスメッセージ欄を返す関数。
    def job_status(self):
        if self.job_kind == "selfplay":
            return self.self_status
        return self.train_status if self.job_kind == "train" else self.comparison_status

    # 自己対局プロセスから届いた世代・対局・更新の連絡を自己対局タブへ表示する関数。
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
            self.pending_selfplay_selection = (report["latest_model"], report["from_model"]) if report["latest_model"] else None
            if not report["stopped"]:
                self.self_progress.setValue(1000)
            return
        if "generation" in event:
            generations = event.get("generations", self.self_generations.value())
            self.self_progress.setValue(int(1000 * (event["generation"] - (name != "selfplay_generation")) / generations))

    # 別プロセスの起動失敗などが起きたときにエラー内容を画面へ表示する関数。
    def process_error(self, text):
        self.job_error = True
        self.log.appendPlainText(f"実行エラー：{text}")
        self.job_status().setText(f"実行エラー：{text}")
        if self.process.state() == QProcess.NotRunning:
            self.set_busy(False)

    # 停止合図用の空ファイルを作成し、別プロセスに「区切りの良い所で保存して止まる」よう伝える関数。
    def stop_job(self):
        if self.stop_file:
            self.stop_file.touch()
            self.stop_train.setEnabled(False)
            self.stop_match.setEnabled(False)
            self.stop_selfplay.setEnabled(False)
            target = self.job_status()
            target.setText("現在の処理の区切りで停止します…")

    # 別プロセスの終了後に残りの出力を回収し、ボタンやモデル一覧を最新の状態へ戻す関数。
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
        pending = getattr(self, "pending_selfplay_selection", None)
        if pending:
            latest_model, from_model = pending
            self.pending_selfplay_selection = None
            for combo in (self.game_model, self.compare_a, self.self_source):
                index = combo.findData(latest_model)
                if index >= 0:
                    combo.setCurrentIndex(index)
            previous = self.compare_b.findData(from_model)
            if previous >= 0:
                self.compare_b.setCurrentIndex(previous)
        if self.stop_file:
            self.stop_file.unlink(missing_ok=True)
        if self.close_requested:
            self.close()

    # ウィンドウを閉じるとき、実行中の学習や裏スレッドが安全に終わるのを待ってから途中棋譜を保存して閉じる関数。
    def closeEvent(self, event):
        # 学習などが動いている間は、いったん閉じるのをやめて停止を依頼し、
        # 保存が終わって job_finished が呼ばれた後に改めて閉じます（close_requested がその目印）。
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
