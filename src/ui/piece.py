"""盤上と持ち駒で使う、共通の駒の描画です。"""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QPushButton


# 駒の輪郭を中心からの比率で定義し、盤上でも持ち駒の枠でも同じ形を使います。
PIECE_OUTLINE = QPainterPath(QPointF(0, -.46))
PIECE_OUTLINE.lineTo(.29, -.30)
PIECE_OUTLINE.lineTo(.39, .40)
PIECE_OUTLINE.lineTo(-.39, .40)
PIECE_OUTLINE.lineTo(-.29, -.30)
PIECE_OUTLINE.closeSubpath()


def draw_piece(painter, center, size, name, *, promoted=False, rotated=False, empty=False):
    painter.save()
    painter.translate(center)
    if rotated:
        painter.rotate(180)

    painter.save()
    # 比率で描く輪郭と、ピクセルで読みやすさを調整する文字とで、座標系を分けます。
    painter.scale(size, size)
    if empty:
        painter.setPen(QPen(QColor("#626960"), .025))
        painter.setBrush(QColor("#303630"))
    else:
        painter.fillPath(PIECE_OUTLINE.translated(0, .042), QColor(44, 25, 13, 95))
        wood = QLinearGradient(-.28, -.43, .34, .43)
        wood.setColorAt(0, QColor("#fff0c8"))
        wood.setColorAt(.62, QColor("#eacd98"))
        wood.setColorAt(1, QColor("#c99a60"))
        painter.setPen(QPen(QColor("#785235"), .022))
        painter.setBrush(wood)
    painter.drawPath(PIECE_OUTLINE)
    painter.restore()

    font = QFont()
    font.setFamilies(["Hiragino Mincho ProN", "Yu Mincho", "Noto Serif CJK JP"])
    font.setPixelSize(max(1, round(size * .51)))
    font.setWeight(QFont.Bold)
    painter.setFont(font)
    painter.setPen(QColor("#969c8e" if empty else "#8a2e22" if promoted else "#30231d"))
    painter.drawText(QRectF(-size * .38, -size * .32, size * .76, size * .65), Qt.AlignCenter, name)
    painter.restore()


class HandPieceButton(QPushButton):
    def __init__(self, piece_name):
        super().__init__()
        self.piece_name = piece_name
        self.count = 0
        self.setFixedSize(44, 44)
        self.setCursor(Qt.PointingHandCursor)
        self.set_count(0)

    def set_count(self, count):
        # 見た目は自前で描きますが、ボタンのテキストも更新し、読み上げやテストで枚数を取得できるようにします。
        self.count = count
        self.setText(f"{self.piece_name} {count}")
        self.setAccessibleName(f"持ち駒の{self.piece_name}、{count}枚")
        self.setToolTip(f"{self.piece_name} {count}枚")
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        selected = self.isChecked() or self.hasFocus()
        hovered = self.isEnabled() and self.underMouse()
        border = "#c9ab71" if selected else "#859a85" if hovered else "#484f46"
        background = "#485646" if selected else "#3a4439" if hovered else "#292e29"
        painter.setPen(QPen(QColor(border)))
        painter.setBrush(QColor(background))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 6, 6)
        draw_piece(painter, QPointF(21, 21), 36, self.piece_name, empty=self.count == 0)
        if self.count:
            badge = QRectF(self.width() - 20, self.height() - 17, 18, 15)
            painter.setBrush(QColor("#242820"))
            painter.setPen(QPen(QColor("#c9ab71")))
            painter.drawRoundedRect(badge, 5, 5)
            font = self.font()
            font.setPixelSize(10)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QColor("#fff2cf"))
            painter.drawText(badge, Qt.AlignCenter, str(self.count))
        painter.end()
