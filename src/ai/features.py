"""盤面と着手を、ニューラルネットワーク用の数値に変換します。

手番側を常に「自分」として扱い、後手番では盤面を180度回転します。
マス番号はcshogiと同じく、筋×9＋段です。配列の軸もこの順番です。
"""
import cshogi
import numpy as np

CHANNELS = 42  # 自分/相手の14種類の駒 + 自分/相手の7種類の持ち駒
ACTION_PLANES = 169  # 移動元81×成りの有無2 + 駒打ち7種類
ACTION_SIZE = ACTION_PLANES * 81
FORMAT_VERSION = 1
HAND_MAX = np.array([18, 4, 4, 4, 4, 2, 2], dtype=np.float32)


def canonical_square(square, turn):
    return square if turn == cshogi.BLACK else 80 - square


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


def move_label(move, turn):
    to_square = canonical_square(cshogi.move_to(move), turn)
    if cshogi.move_is_drop(move):
        plane = 162 + cshogi.move_drop_hand_piece(move)
    else:
        plane = canonical_square(cshogi.move_from(move), turn)
        if cshogi.move_is_promotion(move):
            plane += 81
    return plane * 81 + to_square


def legal_moves_and_labels(board):
    moves = list(board.legal_moves)
    return moves, [move_label(move, board.turn) for move in moves]
