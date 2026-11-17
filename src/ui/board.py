# 盤面の描画とクリック位置の通知を担当するQtの部品です。着手を決定するのはwindow.py側です。
# 表示の座標（左から何列・上から何行）とcshogiのマス番号を混同しないことが読み解く要点です。

import cshogi
from PySide6.QtCore import Qt, QRectF, QPointF, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QFont, QPolygonF
from PySide6.QtWidgets import QWidget
from src.game.rules import PIECE_NAMES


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

    # Qtが必要なときに呼び出す再描画処理です。背景・選択表示・罫線・駒の順に重ねます。
    # 駒ごとのsave()/restore()で回転や座標移動を戻し、次の駒の描画へ影響しないようにします。
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        left, top, cell = self.geometry_values()
        side = cell * 9
        p.fillRect(QRectF(left - 7, top - 7, side + 14, side + 14), QColor("#e8d4b0"))
        p.fillRect(QRectF(left, top, side, side), QColor("#f5e5c6"))
        for column in range(9):
            for row in range(9):
                sq = self.display_square(column, row)
                rect = QRectF(left + column * cell, top + row * cell, cell, cell)
                if self.last_move and sq in self.last_move:
                    p.fillRect(rect, QColor("#e6cf96"))
                if sq == self.selected:
                    p.fillRect(rect, QColor("#adc6d5"))
                elif sq in self.destinations:
                    p.fillRect(rect, QColor("#d7ddbf"))
        p.setPen(QPen(QColor("#79684a"), 0.8))
        for i in range(10):
            p.drawLine(QPointF(left + i * cell, top), QPointF(left + i * cell, top + side))
            p.drawLine(QPointF(left, top + i * cell), QPointF(left + side, top + i * cell))
        p.setPen(QColor("#8c806e"))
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
                if not piece:
                    if square in self.destinations:
                        p.setPen(Qt.NoPen)
                        p.setBrush(QColor("#809a73"))
                        p.drawEllipse(QPointF(left + (column + .5) * cell, top + (row + .5) * cell), cell * .065, cell * .065)
                    continue
                color = 1 if piece & 16 else 0
                kind = piece & 15
                p.save()
                p.translate(left + (column + .5) * cell, top + (row + .5) * cell)
                if color != int(self.flipped):
                    p.rotate(180)
                polygon = QPolygonF([QPointF(0, -.42 * cell), QPointF(.28 * cell, -.27 * cell),
                                     QPointF(.36 * cell, .39 * cell), QPointF(-.36 * cell, .39 * cell), QPointF(-.28 * cell, -.27 * cell)])
                p.setBrush(QColor("#fff4dc"))
                p.setPen(QPen(QColor("#bda57e"), .8))
                p.drawPolygon(polygon)
                p.setPen(QColor("#a54837") if kind >= 9 else QColor("#303027"))
                font = QFont("Hiragino Mincho ProN")
                font.setPixelSize(int(cell * .45))
                font.setBold(True)
                p.setFont(font)
                p.drawText(QRectF(-cell * .35, -cell * .27, cell * .7, cell * .65), Qt.AlignCenter, PIECE_NAMES[kind])
                p.restore()
        p.end()

    # ピクセル座標から//cellでマス位置へ変換し、盤内のクリックだけを通知します。
    # 盤面の状態そのものはここでは変更しません。
    def mousePressEvent(self, event):
        left, top, cell = self.geometry_values()
        column = int((event.position().x() - left) // cell)
        row = int((event.position().y() - top) // cell)
        if 0 <= row < 9 and 0 <= column < 9:
            self.square_clicked.emit(self.display_square(column, row))

