"""【1/6】盤面→(42,9,9)特徴量配列、指し手→0〜13688整数ラベルの相互変換。

cshogiのマス番号は (筋-1)×9 + (段-1)（1一=0、5五=40、9九=80）のため、
reshape(42,9,9) 後の軸は「第1軸=筋、第2軸=段」になります。
"""
import cshogi
import numpy as np

CHANNELS = 42       # 自分/相手の盤上14駒種 + 自分/相手の持ち駒7種
ACTION_PLANES = 169  # 移動元81×成りの有無2 + 駒打ち7種
ACTION_SIZE = ACTION_PLANES * 81
FORMAT_VERSION = 1
HAND_MAX = np.array([18, 4, 4, 4, 4, 2, 2], dtype=np.float32)


# 後手番のときだけマス番号を180度回転（80 - square）させ、常に「手番側から見た座標」にそろえる関数。
def canonical_square(square, turn):
    return square if turn == cshogi.BLACK else 80 - square


# 将棋盤の駒配置と両者の持ち駒を、AIが読み取れる「42枚の9×9数字シート」に翻訳する関数。
def encode_board(board):
    x = np.zeros((CHANNELS, 81), dtype=np.float32)
    turn = board.turn
    for square, piece in enumerate(board.pieces):
        if not piece:
            continue
        color = 1 if piece & 16 else 0
        kind = piece & 15
        channel = (0 if color == turn else 14) + kind - 1
        x[channel, canonical_square(square, turn)] = 1.0
    hands = board.pieces_in_hand
    for side, color in enumerate((turn, 1 - turn)):
        for kind, count in enumerate(hands[color]):
            x[28 + side * 7 + kind, :] = count / HAND_MAX[kind]
    return x.reshape(CHANNELS, 9, 9)


# 1つの指し手（どこからどこへ・成り・駒打ち）を、0〜13688の通し番号に変換する関数。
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
