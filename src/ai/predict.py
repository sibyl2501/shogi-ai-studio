# 【読む順番 3/6】学習済みモデルの出力から、実際に指す合法手を1つ選びます。
# board → encode_board → model → 合法手の点数 → 最大値または確率抽選、の順です。
# このファイルでは重みを更新せず、先読み探索も行いません。

import numpy as np
import torch
from .features import encode_board, legal_moves_and_labels
from .model import load_model


class Player:
    # pathが未指定または文字列randomなら、ネットワークを使わず合法手を等確率で選びます。
    # 未学習ニューラルネットと、合法手ランダムは異なる比較対象です。
    def __init__(self, path=None):
        self.model = None
        self.metadata = {"kind": "random", "label": "合法手ランダム"}
        if path and str(path) != "random":
            self.model, self.metadata = load_model(path)

    def choose(self, board, rng=None, temperature=0.0):
        # rngは乱数生成器。外から渡すと対局全体で乱数の状態を引き継げます。
        # 省略すると呼び出しごとにseed=0から始まるため、常に新しい乱数列になるわけではありません。
        rng = rng or np.random.default_rng(0)
        moves, labels = legal_moves_and_labels(board)
        if not moves:
            return None
        if self.model is None:
            return moves[int(rng.integers(len(moves)))]
        # 推論だけなので計算履歴を作らず、メモリ消費を抑えます。
        # (42,9,9)にunsqueeze(0)で局面数の軸を追加し、(1,42,9,9)にします。
        # [0,labels]で1局面目の合法手の点数だけを抜き出します。ルールをAIに推測させる必要はありません。
        with torch.inference_mode():
            x = torch.from_numpy(encode_board(board)).unsqueeze(0)
            logits = self.model(x)[0, labels].numpy().astype(np.float64)
        if not np.isfinite(logits).all():
            raise ValueError("モデルが正常な数値を出力しませんでした。")
        # temperature（温度）が0以下なら、最大点の手を決定的に選びます。
        # 正ならsoftmaxで抽選します。温度が低いほど高得点の手に集中し、高いほど分散します。
        # 温度による抽選は探索木の先読みとは異なります。
        if temperature <= 0:
            return moves[int(np.argmax(logits))]
        # softmaxはp_i=exp(z_i/T)/Σexp(z_j/T)。合計1の確率へ変換します。
        # 全点数から最大値を引いても確率比は同じです。指数関数の値が大きくなりすぎるのを防ぎます。
        # これも「勝率」ではなく、この局面でその手を選ぶ確率です。
        scores = (logits - logits.max()) / max(temperature, 0.01)
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum()
        return moves[int(rng.choice(len(moves), p=probabilities))]

