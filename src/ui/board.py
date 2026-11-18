# 盤面の描画とクリック位置の通知を担当するQtの部品です。着手を決定するのはwindow.py側です。
# 表示の座標（左から何列・上から何行）とcshogiのマス番号を混同しないことが読み解く要点です。

import cshogi
from PySide6.QtCore import Qt, QRectF, QPointF, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QFont
from PySide6.QtWidgets import QWidget
from src.game.rules import PIECE_NAMES
from .piece import draw_piece


class ShogiBoard(QWidget):
    # Signalは他の部品へ知らせる通知です。ここではクリックされたマス番号を整数で送ります。
    square_clicked = Signal(int)

    def __init__(self):
        super().__init__()
        self.board = cshogi.Board()
        self.flipped = False
        self.selected = None
        self.destinations = set()
        self.last_move = None
        self.setMinimumSize(450, 450)
        self.setCursor(Qt.PointingHandCursor)

    # ウィンドウに合わせた盤面の左端・上端・1マスの大きさを返します。
    # 描画とクリック判定で同じ計算を使うことで、見えているマスと押せるマスをそろえます。
    def geometry_values(self):
        side = min(self.width() - 60, self.height() - 48)
        return (self.width() - side) / 2, (self.height() - side) / 2 + 5, side / 9

    # 先手から見ると左端が9筋なので8-columnとします。後手表示ならさらに180度反転します。
    # features.pyの反転はAI入力用、こちらは人が見る画面用です。
    def display_square(self, column, row):
        square = (8 - column) * 9 + row
        return 80 - square if self.flipped else square

    def paint_wood(self, painter, rect):
        # 木目は同じ曲線を毎回描きます。着手で再描画しても、背景の模様は動きません。
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#141612"))
        painter.drawRoundedRect(rect.adjusted(-8, -7, 8, 11), 5, 5)
        painter.setBrush(QColor("#705038"))
        painter.drawRoundedRect(rect.adjusted(-5, -5, 5, 5), 3, 3)
        wood = QLinearGradient(rect.topLeft(), rect.bottomRight())
        wood.setColorAt(0, QColor("#e3bb7e"))
        wood.setColorAt(.55, QColor("#d6a46a"))
        wood.setColorAt(1, QColor("#c58c54"))
        painter.fillRect(rect, wood)

        painter.save()
        painter.setClipRect(rect)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(93, 52, 24, 27), .65))
        grain = QPainterPath()
        for index in range(48):
            y = rect.top() + (index + .5) * rect.height() / 48
            wave = (index % 5 - 2) * 1.6
            grain.moveTo(rect.left(), y)
            grain.cubicTo(rect.left() + .27 * rect.width(), y + wave,
                          rect.left() + .66 * rect.width(), y - wave, rect.right(), y + wave)
        painter.drawPath(grain)
        painter.restore()

    # Qtが必要なときに呼び出す再描画処理です。木盤・選択表示・罫線・駒の順に重ねます。
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        left, top, cell = self.geometry_values()
        side = cell * 9
        self.paint_wood(p, QRectF(left, top, side, side))
        for column in range(9):
            for row in range(9):
                sq = self.display_square(column, row)
                rect = QRectF(left + column * cell, top + row * cell, cell, cell)
                if self.last_move and sq in self.last_move:
                    p.fillRect(rect, QColor(252, 214, 123, 175))
                if sq == self.selected:
                    p.fillRect(rect, QColor(76, 123, 102, 175))
                elif sq in self.destinations:
                    p.fillRect(rect, QColor(88, 126, 100, 85))
        p.setPen(QPen(QColor("#7a5233"), .85))
        for i in range(10):
            p.drawLine(QPointF(left + i * cell, top), QPointF(left + i * cell, top + side))
            p.drawLine(QPointF(left, top + i * cell), QPointF(left + side, top + i * cell))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#6b462b"))
        for column, row in ((3, 3), (3, 6), (6, 3), (6, 6)):
            p.drawEllipse(QPointF(left + column * cell, top + row * cell), 2.2, 2.2)
        p.setPen(QColor("#d9c6a6"))
        p.setFont(QFont("Hiragino Sans", 10))
        for i in range(9):
            digit = (i + 1) if self.flipped else (9 - i)
            rank = "九八七六五四三二一"[i] if self.flipped else "一二三四五六七八九"[i]
            p.drawText(QRectF(left + i * cell, top - 27, cell, 22), Qt.AlignCenter, str(digit))
            p.drawText(QRectF(left + side + 9, top + i * cell, 20, cell), Qt.AlignCenter, rank)
        for column in range(9):
            for row in range(9):
                square = self.display_square(column, row)
                piece = self.board.pieces[square]
                center = QPointF(left + (column + .5) * cell, top + (row + .5) * cell)
                if not piece:
                    if square in self.destinations:
                        p.setPen(Qt.NoPen)
                        p.setBrush(QColor("#496951"))
                        p.drawEllipse(center, cell * .08, cell * .08)
                    continue
                color = 1 if piece & 16 else 0
                kind = piece & 15
                draw_piece(p, center, cell, PIECE_NAMES[kind], promoted=kind >= 9, rotated=color != int(self.flipped))
        p.end()

    # ピクセル座標から//cellでマス位置へ変換し、盤内のクリックだけを通知します。
    # 盤面の状態そのものはここでは変更しません。
    def mousePressEvent(self, event):
        left, top, cell = self.geometry_values()
        column = int((event.position().x() - left) // cell)
        row = int((event.position().y() - top) // cell)
        if 0 <= row < 9 and 0 <= column < 9:
            self.square_clicked.emit(self.display_square(column, row))

