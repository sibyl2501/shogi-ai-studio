"""盤面・駒・持ち駒ボタンのカスタム描画とクリック座標の通知。"""
import cshogi
from PySide6.QtCore import Qt, QRectF, QPointF, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QFont
from PySide6.QtWidgets import QPushButton, QWidget
from src.game.rules import PIECE_NAMES

# 駒の五角形の輪郭。中心を(0,0)、駒の大きさを1とした座標で作っておき、描くときに拡大して使います。
PIECE_OUTLINE = QPainterPath(QPointF(0, -.46))
PIECE_OUTLINE.lineTo(.29, -.30)
PIECE_OUTLINE.lineTo(.39, .40)
PIECE_OUTLINE.lineTo(-.39, .40)
PIECE_OUTLINE.lineTo(-.29, -.30)
PIECE_OUTLINE.closeSubpath()


# 盤上や持ち駒枠の指定された位置に、五角形の木目駒と駒の文字（成駒は赤・相手駒は逆向き）を描く関数。
def draw_piece(painter, center, size, name, *, promoted=False, rotated=False, empty=False):
    painter.save()
    painter.translate(center)
    if rotated:
        painter.rotate(180)

    painter.save()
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


# 持ち駒1種類分の駒イラストと残り枚数バッジを表示し、クリックで選択できるボタン部品。
class HandPieceButton(QPushButton):
    # 持ち駒の種類名を受け取り、ボタンの大きさと初期枚数（0枚）を設定する初期化処理。
    def __init__(self, piece_name):
        super().__init__()
        self.piece_name = piece_name
        self.count = 0
        self.setFixedSize(44, 44)
        self.setCursor(Qt.PointingHandCursor)
        self.set_count(0)

    # 持ち駒の所持枚数を更新し、画面の再描画を予約する関数。
    def set_count(self, count):
        self.count = count
        self.setText(f"{self.piece_name} {count}")
        self.setAccessibleName(f"持ち駒の{self.piece_name}、{count}枚")
        self.setToolTip(f"{self.piece_name} {count}枚")
        self.update()

    # ボタンの枠・駒の絵・右下の枚数バッジを実際に画面へ描く関数。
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


# 木目の将棋盤・駒・移動先ハイライトを描き、クリックされたマス番号を親画面へ知らせる盤面部品。
class ShogiBoard(QWidget):
    square_clicked = Signal(int)

    # 空の将棋盤と表示状態（反転なし・未選択）を用意する初期化処理。
    def __init__(self):
        super().__init__()
        self.board = cshogi.Board()
        self.flipped = False
        self.selected = None
        self.destinations = set()
        self.last_move = None
        self.setMinimumSize(450, 450)
        self.setCursor(Qt.PointingHandCursor)

    # ウィンドウの大きさに合わせて「盤の左端・上端・1マスの幅」を計算して返す関数。
    def geometry_values(self):
        side = min(self.width() - 60, self.height() - 48)
        return (self.width() - side) / 2, (self.height() - side) / 2 + 5, side / 9

    # 画面上の「左から何列目・上から何行目」を、将棋のマス番号（0〜80）に変換する関数。
    def display_square(self, column, row):
        # 画面の左端の列は9筋なので (8 - 列) で筋を求め、マス番号 = (筋-1)×9 + (段-1) にします。
        # 盤を反転して表示しているときは、180度回したマス（80 - 番号）になります。
        square = (8 - column) * 9 + row
        return 80 - square if self.flipped else square

    # 将棋盤の枠と木目模様の背景を描く関数。
    def paint_wood(self, painter, rect):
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

    # 木盤・選択マスの色・罫線・筋段の数字・盤上の駒を順番に重ねて描く関数。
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
                # 種類番号9以上は成駒（赤字で描く）。手前側にいない側の駒は逆さまに描きます。
                draw_piece(p, center, cell, PIECE_NAMES[kind], promoted=kind >= 9, rotated=color != int(self.flipped))
        p.end()

    # マウスで押された画面位置からどのマスかを割り出し、盤内ならクリック通知（square_clicked）を送る関数。
    def mousePressEvent(self, event):
        left, top, cell = self.geometry_values()
        column = int((event.position().x() - left) // cell)
        row = int((event.position().y() - top) // cell)
        if 0 <= row < 9 and 0 <= column < 9:
            self.square_clicked.emit(self.display_square(column, row))
