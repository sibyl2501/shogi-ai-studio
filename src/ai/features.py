"""【1/6】盤面→(42,9,9)特徴量配列、指し手→0〜13688整数ラベルの相互変換。

cshogiのマス番号は (筋-1)×9 + (段-1)（1一=0、5五=40、9九=80）のため、
reshape(42,9,9) 後の軸は「第1軸=筋、第2軸=段」になります。

【なぜ数字に変えるのか】
AI（ニューラルネット）は数字の配列しか扱えません。そこで盤面を「42枚の9×9の0/1シート」に、
指し手を「0〜13688の通し番号」に変換します。この変換の決まりは学習時と対局時で完全に同じでなければなりません。
"""
import cshogi
import numpy as np

CHANNELS = 42       # 自分/相手の盤上14駒種 + 自分/相手の持ち駒7種
ACTION_PLANES = 169  # 移動元81×成りの有無2 + 駒打ち7種
ACTION_SIZE = ACTION_PLANES * 81
# 変換の決まりを変えたら、この番号を上げます。古い形式のモデルや再開データを誤って使わないための目印です。
FORMAT_VERSION = 1
# 持ち駒の最大枚数（歩18・香桂銀金4・角飛2）。枚数をこれで割って 0〜1 の値にそろえます。
HAND_MAX = np.array([18, 4, 4, 4, 4, 2, 2], dtype=np.float32)


# 後手番のときだけマス番号を180度回転（80 - square）させ、常に「手番側から見た座標」にそろえる関数。
# こうするとAIは「自分が先手か後手か」を気にせず、いつも自分が下側にいる盤面だけを覚えればよくなります。
def canonical_square(square, turn):
    return square if turn == cshogi.BLACK else 80 - square


# 将棋盤の駒配置と両者の持ち駒を、AIが読み取れる「42枚の9×9数字シート」に翻訳する関数。
#   シート 0〜13 ：手番側（自分）の盤上の駒（歩・香・桂・銀・角・飛・金・玉・と・杏・圭・全・馬・龍 の14種）
#   シート14〜27 ：相手の盤上の駒（同じ14種）
#   シート28〜34 ：自分の持ち駒7種（盤全体を「枚数÷最大枚数」の値で塗りつぶす）
#   シート35〜41 ：相手の持ち駒7種
def encode_board(board):
    x = np.zeros((CHANNELS, 81), dtype=np.float32)
    turn = board.turn
    for square, piece in enumerate(board.pieces):
        if not piece:
            continue
        color = 1 if piece & 16 else 0  # 16のビットが立っていれば後手の駒
        kind = piece & 15                 # 下位4ビットが駒の種類（1〜14）
        # 自分の駒なら 0〜13、相手の駒なら 14〜27 のシートに置きます（種類番号は1始まりなので -1 します）。
        channel = (0 if color == turn else 14) + kind - 1
        x[channel, canonical_square(square, turn)] = 1.0
    hands = board.pieces_in_hand
    # side=0 が自分（手番側）、side=1 が相手になるように並べ替えて持ち駒を書き込みます。
    for side, color in enumerate((turn, 1 - turn)):
        for kind, count in enumerate(hands[color]):
            x[28 + side * 7 + kind, :] = count / HAND_MAX[kind]
    return x.reshape(CHANNELS, 9, 9)


# 1つの指し手（どこからどこへ・成り・駒打ち）を、0〜13688の通し番号に変換する関数。
#   番号 = 種類 × 81 + 移動先マス
#   種類   0〜80 ：盤上の駒を「その移動元マス」から動かす（成らない）
#   種類  81〜161：盤上の駒を移動元マスから動かして成る（移動元 + 81）
#   種類 162〜168：持ち駒を打つ（162 + 持ち駒の種類）
# マス番号は手番側から見た座標にそろえるので、先手と後手で同じ意味の手は同じ番号になります。
def move_label(move, turn):
    to_square = canonical_square(cshogi.move_to(move), turn)
    if cshogi.move_is_drop(move):
        plane = 162 + cshogi.move_drop_hand_piece(move)
    else:
        plane = canonical_square(cshogi.move_from(move), turn)
        if cshogi.move_is_promotion(move):
            plane += 81
    return plane * 81 + to_square


# 今の盤面でルール上指せるすべての手（合法手）と、それに対応する通し番号のリストをセットで返す関数。
def legal_moves_and_labels(board):
    moves = list(board.legal_moves)
    return moves, [move_label(move, board.turn) for move in moves]
