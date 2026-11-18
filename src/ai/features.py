# 【読む順番 1/6】局面 → 数値配列、指し手 → 整数ラベル、という対応表を作るファイルです。
# ニューラルネットワークは「歩」などの文字を直接扱わず、数値の並びを受け取ります。
# ここでの約束は dataset.py（正解作成）・model.py（出力）・predict.py（手の選択）で共通です。
# 形式を変えると保存済みモデルや学習データとの対応も変わるので、FORMAT_VERSIONの管理が必要です。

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
# 持ち駒の順は歩・香・桂・銀・金・角・飛。全40枚中、それぞれ最大で持てる枚数です。
# 例えば歩9枚は9/18=0.5にします。駒の種類ごとの数値の桁をそろえる正規化です。
HAND_MAX = np.array([18, 4, 4, 4, 4, 2, 2], dtype=np.float32)


# canonical（基準を統一する）：後手番ならマス番号sを80-sに変え、180度回転します。
# 先手・後手で別々に同じ配置を学び直す負担を減らし、常に手番側の視点を使います。
# これは画面の反転ではなく、AIへ渡すデータの座標変換です。
def canonical_square(square, turn):
    return square if turn == cshogi.BLACK else 80 - square


def encode_board(board):
    # xの形は最初(42,81)。42枚の「盤面と同じ大きさの数値の層」を重ねるイメージです。
    # 0〜13層が自分の盤上の駒、14〜27層が相手。成駒を含む14種類を区別します。
    # 残り14層は両者の7種類の持ち駒です。空のマスには盤上の駒の1を立てません。
    x = np.zeros((CHANNELS, 81), dtype=np.float32)
    turn = board.turn
    for square, piece in enumerate(board.pieces):
        if not piece:
            continue
        # cshogiは駒の種類と色を1整数にまとめています。&はビットごとのAND演算です。
        # 16のビットで色を調べ、下位4ビット（&15）で種類だけを取り出します。
        color = 1 if piece & 16 else 0
        kind = piece & 15
        channel = (0 if color == turn else 14) + kind - 1
        x[channel, canonical_square(square, turn)] = 1.0
    hands = board.pieces_in_hand
    for side, color in enumerate((turn, 1 - turn)):
        for kind, count in enumerate(hands[color]):
            # 持ち駒には位置がないので、その種類の層の全81マスに同じ枚数比を入れます。
            # 最後のreshapeは数値を変えず(42,9,9)に並べ直し、CNN用の縦横を用意します。
            x[28 + side * 7 + kind, :] = count / HAND_MAX[kind]
    return x.reshape(CHANNELS, 9, 9)


# 手を0〜13688の整数に符号化します（169×81=13689候補）。
# 移動元81マス×成りの有無2通り=162層、持ち駒を打つ7種類=7層です。
# label=plane×81+移動先。例えば先手の7六歩（7g7f）は、移動元60・移動先59なので4919です。
# 棋譜ではこの番号を正解として保存し、対局ではCNNの出力からこの番号の点数を読みます。
# 全候補が合法なわけではありません。二歩などはcshogiの合法手リストで除きます。
def move_label(move, turn):
    to_square = canonical_square(cshogi.move_to(move), turn)
    if cshogi.move_is_drop(move):
        plane = 162 + cshogi.move_drop_hand_piece(move)
    else:
        plane = canonical_square(cshogi.move_from(move), turn)
        if cshogi.move_is_promotion(move):
            plane += 81
    return plane * 81 + to_square


# moves[i]とlabels[i]が同じ手を表す、長さのそろった2リストを返します。
# モデルのlabels[i]番目の点数を読むと、moves[i]をどれだけ選びたいかが分かります。
def legal_moves_and_labels(board):
    moves = list(board.legal_moves)
    return moves, [move_label(move, board.turn) for move in moves]

