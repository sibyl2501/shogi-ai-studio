"""KIF棋譜を読み込み、各手の簡易形勢（駒の損得）をグラフと盤面で確認するタブ。"""
from pathlib import Path
import cshogi
from PySide6.QtCore import Qt, QPointF, QRectF, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QFont
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel, QPushButton,
    QListWidget, QFileDialog, QMessageBox
)
from src.paths import RECORDS
from src.game.dataset import read_kif
from src.game.rules import (
    HAND_NAMES, EVALUATION_LIMIT, describe_move, outcome,
    declaring_win, material_score, position_evaluation
)
from .board import ShogiBoard, HandPieceButton


# KIFファイルを最初から最後まで再生し、0手目〜最終手の盤面・駒損得・直前からの変化量を計算して返す関数。
def analyze_kif(path):
    initial, positions, _, encoding = read_kif(path)
    board = cshogi.Board(initial)
    entries = []
    start_score, start_label = position_evaluation(board)
    entries.append({
        "ply": 0,
        "move_text": "開始局面",
        "usi": None,
        "sfen": board.sfen(),
        "score": start_score,
        "raw_score": start_score,
        "delta": 0,
        "label": start_label,
        "last_move": None,
        "check": board.is_check(),
    })

    previous_score = start_score
    final_result = None
    for ply, (_, _, usi) in enumerate(positions, 1):
        move = board.move_from_usi(usi)
        turn = board.turn
        move_text = ("▲" if turn == 0 else "△") + describe_move(board, move)
        last_move = {cshogi.move_to(move)}
        if not cshogi.move_is_drop(move):
            last_move.add(cshogi.move_from(move))
        board.push(move)

        # 解析では手数上限で打ち切らないよう、上限を非常に大きく（10000手）しています。
        result = outcome(board, max_plies=10000)
        if result is None and declaring_win(board):
            result = (board.turn, "入玉宣言可能（27点法）")
        raw = material_score(board)
        # 勝敗による「±3000点」表示は最終手だけに使い、途中の手は駒の損得で評価します。
        score, label = position_evaluation(board, result if ply == len(positions) else None)
        if ply == len(positions):
            final_result = result
        entries.append({
            "ply": ply,
            "move_text": move_text,
            "usi": usi,
            "sfen": board.sfen(),
            "score": score,
            "raw_score": raw,
            "delta": raw - previous_score,
            "label": label,
            "last_move": last_move,
            "check": board.is_check(),
        })
        previous_score = raw

    max_black = max(entries, key=lambda e: e["raw_score"])
    max_white = min(entries, key=lambda e: e["raw_score"])
    return {
        "path": str(path),
        "name": Path(path).name,
        "encoding": encoding,
        "moves": len(positions),
        "entries": entries,
        "result": final_result,
        "max_black": max_black,
        "max_white": max_white,
    }


# 1局を通した形勢の揺れ動きを折れ線グラフで描き、クリックされた手数へジャンプさせる部品。
class EvaluationChart(QWidget):
    step_selected = Signal(int)

    # 空のグラフ状態とカーソル形状を用意する初期化処理。
    def __init__(self):
        super().__init__()
        self.entries = []
        self.current_index = 0
        self.setMinimumHeight(200)
        self.setCursor(Qt.PointingHandCursor)

    # 新しく解析した1局分の形勢データをグラフへセットして再描画する関数。
    def set_data(self, entries, current_index=0):
        self.entries = entries
        self.current_index = current_index
        self.update()

    # グラフ上の赤い現在位置カーソルを指定した手数へ動かして再描画する関数。
    def set_current_index(self, index):
        if self.entries:
            self.current_index = min(max(0, index), len(self.entries) - 1)
            self.update()

    # 目盛りや余白を除いた、折れ線を実際に描く四角い領域を返す関数。
    def plot_rect(self):
        return QRectF(56, 20, max(40, self.width() - 78), max(40, self.height() - 52))

    # 手数（0手目〜最終手）をグラフ内の横位置（x座標）に変換する関数。
    def _x_for(self, rect, index):
        total = max(len(self.entries) - 1, 1)
        return rect.left() + index / total * rect.width()

    # 形勢の点数（先手プラス・後手マイナス）をグラフ内の縦位置（y座標）に変換する関数。
    def _y_for(self, rect, score, limit):
        clamped = max(-limit, min(limit, score))
        mid = rect.center().y()
        return mid - (clamped / limit) * (rect.height() / 2)

    # 目盛り・先後色分けの塗り・形勢の折れ線・現在手数の赤い縦線を画面へ描く関数。
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        rect = self.plot_rect()

        p.fillRect(rect, QColor("#ffffff"))
        p.setPen(QColor("#e0e6eb"))
        p.drawRect(rect)
        for i in range(5):
            y = rect.top() + i * rect.height() / 4
            if i == 2:
                p.setPen(QPen(QColor("#9aa8b6"), 1.2, Qt.DashLine))
            else:
                p.setPen(QColor("#e9eef2"))
            p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))

        if not self.entries:
            p.setPen(QColor("#8a96a1"))
            p.drawText(rect, Qt.AlignCenter, "KIFファイルを読み込むと、形勢の推移グラフが表示されます")
            p.end()
            return

        peak = max(abs(e["score"]) for e in self.entries)
        # 縦軸の範囲を、その棋譜の最大の差を500点単位で切り上げた値にします（最低±1000、最大±3000）。
        limit = min(EVALUATION_LIMIT, max(1000, ((peak + 499) // 500) * 500))

        p.setFont(QFont("Hiragino Sans", 10))
        p.setPen(QColor("#6d7b8a"))
        for i, ratio in enumerate((1.0, 0.5, 0.0, -0.5, -1.0)):
            value = int(limit * ratio)
            y = rect.top() + i * rect.height() / 4
            text = f"+{value}" if value > 0 else str(value)
            p.drawText(QRectF(2, y - 9, 48, 18), Qt.AlignRight | Qt.AlignVCenter, text)

        mid_y = rect.center().y()
        points = [QPointF(self._x_for(rect, i), self._y_for(rect, e["score"], limit))
                  for i, e in enumerate(self.entries)]

        if len(points) >= 2:
            area = QPainterPath(QPointF(points[0].x(), mid_y))
            for pt in points:
                area.lineTo(pt)
            area.lineTo(QPointF(points[-1].x(), mid_y))
            area.closeSubpath()

            # 同じ塗り領域を「上半分だけ（青＝先手有利）」「下半分だけ（茶＝後手有利）」に切り抜いて2回塗ります。
            p.save()
            p.setClipRect(QRectF(rect.left(), rect.top(), rect.width(), rect.height() / 2))
            p.fillPath(area, QColor(45, 115, 140, 58))
            p.restore()

            p.save()
            p.setClipRect(QRectF(rect.left(), mid_y, rect.width(), rect.height() / 2))
            p.fillPath(area, QColor(199, 150, 86, 68))
            p.restore()

            line = QPainterPath(points[0])
            for pt in points[1:]:
                line.lineTo(pt)
            p.setPen(QPen(QColor("#285e76"), 2.0))
            p.setBrush(Qt.NoBrush)
            p.drawPath(line)

        if 0 <= self.current_index < len(points):
            cur = points[self.current_index]
            p.setPen(QPen(QColor("#b84b39"), 1.3))
            p.drawLine(QPointF(cur.x(), rect.top()), QPointF(cur.x(), rect.bottom()))
            p.setBrush(QColor("#b84b39"))
            p.setPen(QPen(QColor("#ffffff"), 1.5))
            p.drawEllipse(cur, 4.5, 4.5)

        p.setPen(QColor("#718092"))
        p.drawText(QRectF(rect.left(), rect.bottom() + 8, rect.width(), 20), Qt.AlignLeft | Qt.AlignVCenter, "0手")
        p.drawText(QRectF(rect.left(), rect.bottom() + 8, rect.width(), 20), Qt.AlignCenter,
                   "上：先手有利（＋）　／　下：後手有利（−）　※クリックで手数移動")
        p.drawText(QRectF(rect.left(), rect.bottom() + 8, rect.width(), 20), Qt.AlignRight | Qt.AlignVCenter,
                   f"{len(self.entries) - 1}手")
        p.end()

    # クリックされた横位置から対応する手数を計算し、親タブへ手数変更を知らせる関数。
    def _select_from_x(self, x):
        if not self.entries:
            return
        rect = self.plot_rect()
        if rect.width() <= 0:
            return
        ratio = min(max((x - rect.left()) / rect.width(), 0.0), 1.0)
        index = round(ratio * (len(self.entries) - 1))
        self.step_selected.emit(int(index))

    # グラフが左クリックされたときに、その位置の手数へ移動させる関数。
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._select_from_x(event.position().x())

    # グラフ上をドラッグしたまま動かしたときに、連続して手数を追従させる関数。
    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            self._select_from_x(event.position().x())


# 「棋譜解析」タブ全体の画面（将棋盤プレビュー・形勢グラフ・各手リスト）をまとめる部品。
class AnalysisTab(QWidget):
    # 左側に将棋盤と移動ボタン、右側にKIF読込ボタン・形勢グラフ・手順一覧を並べる初期化処理。
    def __init__(self, parent=None):
        super().__init__(parent)
        self.analysis = None
        self.current_index = 0
        self.flipped = False

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 12, 0, 0)
        outer.setSpacing(14)

        left = QVBoxLayout()
        left_panel = QWidget()
        left_panel.setObjectName("gamePage")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(14, 12, 14, 12)
        left_layout.setSpacing(8)
        self.top_hand_label, self.top_hands = self._build_hand_row(left_layout, "後手の持ち駒")
        self.board_widget = ShogiBoard()
        self.board_widget.setObjectName("shogiBoard")
        self.board_widget.setCursor(Qt.ArrowCursor)
        left_layout.addWidget(self.board_widget, 1)
        self.bottom_hand_label, self.bottom_hands = self._build_hand_row(left_layout, "先手の持ち駒")

        nav = QHBoxLayout()
        for text, callback in (
            ("⏮ 最初", lambda: self.set_ply(0)),
            ("◀ 1手戻る", lambda: self.set_ply(self.current_index - 1)),
            ("▶ 1手進む", lambda: self.set_ply(self.current_index + 1)),
            ("⏭ 最終", lambda: self.set_ply(self._last_ply())),
            ("盤面を反転", self.toggle_flip),
        ):
            btn = QPushButton(text)
            btn.clicked.connect(callback)
            nav.addWidget(btn)
        left_layout.addLayout(nav)
        left.addWidget(left_panel, 1)
        outer.addLayout(left, 6)

        right = QVBoxLayout()
        controls = QGroupBox("1　KIF棋譜を読み込む")
        ctrl_layout = QVBoxLayout(controls)
        top_row = QHBoxLayout()
        open_btn = QPushButton("KIFファイルを開いて形勢判断")
        open_btn.setObjectName("primary")
        open_btn.clicked.connect(self.choose_kif)
        top_row.addWidget(open_btn)
        ctrl_layout.addLayout(top_row)
        self.file_info = QLabel("KIFファイルを選ぶと、各手の駒の損得から形勢グラフを作成します。")
        self.file_info.setWordWrap(True)
        ctrl_layout.addWidget(self.file_info)
        right.addWidget(controls)

        chart_box = QGroupBox("2　形勢推移グラフ（簡易評価：駒の損得）")
        chart_layout = QVBoxLayout(chart_box)
        self.eval_status = QLabel("棋譜を読み込んでください。")
        self.eval_status.setObjectName("status")
        self.eval_status.setWordWrap(True)
        chart_layout.addWidget(self.eval_status)
        self.chart = EvaluationChart()
        self.chart.step_selected.connect(self.set_ply)
        chart_layout.addWidget(self.chart)
        self.peak_info = QLabel("※歩100・香桂300・銀400・金500・角800・飛1000等の駒の損得による簡易形勢です。玉の安全度や詰み・先読み探索は含みません。")
        self.peak_info.setObjectName("subtitle")
        self.peak_info.setWordWrap(True)
        chart_layout.addWidget(self.peak_info)
        right.addWidget(chart_box)

        list_box = QGroupBox("3　各手の形勢一覧")
        list_layout = QVBoxLayout(list_box)
        self.move_list = QListWidget()
        self.move_list.currentRowChanged.connect(self._on_row_changed)
        list_layout.addWidget(self.move_list, 1)
        right.addWidget(list_box, 1)

        outer.addLayout(right, 6)
        self._render_board(cshogi.Board(), None)

    # 盤の上下に並べる閲覧専用の7種類の持ち駒枠を作る関数。
    def _build_hand_row(self, container, title):
        row = QHBoxLayout()
        row.setSpacing(4)
        heading = QLabel(title)
        heading.setObjectName("handLabel")
        row.addWidget(heading)
        buttons = []
        for name in HAND_NAMES:
            btn = HandPieceButton(name)
            btn.setEnabled(False)
            btn.setCursor(Qt.ArrowCursor)
            row.addWidget(btn)
            buttons.append(btn)
        row.addStretch()
        container.addLayout(row)
        return heading, buttons

    # 読み込み済みの棋譜の最終手数を返す関数（未読込なら0）。
    def _last_ply(self):
        return len(self.analysis["entries"]) - 1 if self.analysis else 0

    # ファイル選択画面を開いて、形勢判断したいKIFファイルをユーザーに選んでもらう関数。
    def choose_kif(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "形勢判断するKIF棋譜を選択", str(RECORDS), "KIF棋譜 (*.kif *.kifu)"
        )
        if path:
            self.load_kif(path)

    # 指定されたKIFファイルを解析し、結果を手順リストと形勢グラフへ反映する関数。
    def load_kif(self, path):
        try:
            self.analysis = analyze_kif(path)
        except Exception as exc:
            QMessageBox.warning(self, "KIFを読み込めませんでした", str(exc))
            return

        entries = self.analysis["entries"]
        self.move_list.blockSignals(True)
        self.move_list.clear()
        for entry in entries:
            if entry["ply"] == 0:
                text = f"  0　開始局面　［{entry['label']} / 0］"
            else:
                delta = f" ({entry['delta']:+d})" if entry["delta"] else ""
                text = f"{entry['ply']:3d}　{entry['move_text']}　［{entry['label']} / {entry['score']:+d}{delta}］"
            self.move_list.addItem(text)
        self.move_list.blockSignals(False)

        self.file_info.setText(
            f"読み込み済み：{self.analysis['name']}（全{self.analysis['moves']}手 / {self.analysis['encoding']}）"
        )
        max_b = self.analysis["max_black"]
        max_w = self.analysis["max_white"]
        self.peak_info.setText(
            f"先手最大：{max_b['raw_score']:+d}点（{max_b['ply']}手目）　／　"
            f"後手最大：{max_w['raw_score']:+d}点（{max_w['ply']}手目）\n"
            "※駒の損得による簡易形勢です。玉の安全度・詰み筋・先読み探索は含みません。"
        )
        self.chart.set_data(entries, 0)
        self.set_ply(0)

    # 将棋盤の先手・後手の向きを上下入れ替えて表示し直す関数。
    def toggle_flip(self):
        self.flipped = not self.flipped
        self.top_hand_label.setText("先手の持ち駒" if self.flipped else "後手の持ち駒")
        self.bottom_hand_label.setText("後手の持ち駒" if self.flipped else "先手の持ち駒")
        self._refresh_view()

    # 手順リストの行がクリックされたときに、その手数の局面へ表示を切り替える関数。
    def _on_row_changed(self, row):
        if self.analysis and 0 <= row < len(self.analysis["entries"]) and row != self.current_index:
            self.current_index = row
            self._refresh_view()

    # 指定された手数（0手目〜最終手）へリスト選択・盤面・グラフ位置をまとめて移動させる関数。
    def set_ply(self, index):
        if not self.analysis:
            return
        index = min(max(0, index), len(self.analysis["entries"]) - 1)
        self.current_index = index
        self.move_list.blockSignals(True)
        self.move_list.setCurrentRow(index)
        self.move_list.blockSignals(False)
        self._refresh_view()

    # 現在選ばれている手数の盤面・グラフカーソル・形勢説明文を画面へ反映する関数。
    def _refresh_view(self):
        if not self.analysis:
            self._render_board(cshogi.Board(), None)
            return
        entry = self.analysis["entries"][self.current_index]
        board = cshogi.Board(entry["sfen"])
        self._render_board(board, entry["last_move"])
        self.chart.set_current_index(self.current_index)

        delta_text = f"（直前比 {entry['delta']:+d}）" if entry["ply"] > 0 and entry["delta"] else ""
        check_text = "　／　王手" if entry["check"] else ""
        self.eval_status.setText(
            f"{entry['ply']} / {self.analysis['moves']}手　{entry['move_text']}　｜　"
            f"{entry['label']}（{entry['score']:+d}点）{delta_text}{check_text}"
        )

    # 指定された局面の駒配置と両者の持ち駒枚数を盤面部品へセットして再描画する関数。
    def _render_board(self, board, last_move):
        self.board_widget.board = board
        self.board_widget.flipped = self.flipped
        self.board_widget.selected = None
        self.board_widget.destinations = set()
        self.board_widget.last_move = last_move
        self.board_widget.update()
        top_color = 0 if self.flipped else 1
        bottom_color = 1 - top_color
        for buttons, color in ((self.top_hands, top_color), (self.bottom_hands, bottom_color)):
            for hand, count in enumerate(board.pieces_in_hand[color]):
                buttons[hand].set_count(count)
