"""【3/6】方策モデルの出力から合法手のみを抽出し、実際に指す1手を決めるプレイヤー部品。

AIモデルは「13,689通りすべての指し手」に点数を付けますが、その大半は今の局面では指せない手です。
そこで、ルール上指せる手（合法手）の点数だけを取り出し、その中から1手を選びます。
"""
import numpy as np
import torch
from .features import encode_board, legal_moves_and_labels
from .model import load_model


# 学習済みモデル（または合法手ランダム）を使って局面から指し手を1つ選ぶクラス。
class Player:
    # 指定されたモデルファイルを読み込む初期化処理（"random" や未指定ならランダム指し手モードにする）。
    def __init__(self, path=None):
        self.model = None
        self.metadata = {"kind": "random", "label": "合法手ランダム"}
        if path and str(path) != "random":
            self.model, self.metadata = load_model(path)

    # 今の盤面でルール上指せる手の中から、AIの点数が最も高い手（または温度に応じた確率抽選の手）を1つ返す関数。
    #   rng         … 乱数発生器。比較対局のように「同じ条件なら同じ結果」にしたいときは、種を固定して渡します。
    #   temperature … 0 なら常に最高点の手。大きいほど点数の低い手も選ばれやすくなり、指し手がばらつきます。
    def choose(self, board, rng=None, temperature=0.0):
        # 乱数発生器が渡されなかったときは、毎回違う乱数を使います。
        # （以前は種0で毎回作り直していたため、「合法手ランダム」が毎回同じ手を指していました。）
        rng = rng or np.random.default_rng()
        moves, labels = legal_moves_and_labels(board)
        if not moves:
            return None
        if self.model is None:
            return moves[int(rng.integers(len(moves)))]
        # inference_mode：学習しない（重みを変えない）計算であることを torch に伝え、速く・省メモリにします。
        with torch.inference_mode():
            # unsqueeze(0) で「1局面だけのまとまり（バッチ）」の形 (1,42,9,9) にしてからモデルへ渡します。
            x = torch.from_numpy(encode_board(board)).unsqueeze(0)
            # [0, labels] で、1局面目の出力のうち合法手の番号の点数だけを取り出します。
            logits = self.model(x)[0, labels].numpy().astype(np.float64)
        if not np.isfinite(logits).all():
            raise ValueError("モデルが正常な数値を出力しませんでした。")
        if temperature <= 0:
            return moves[int(np.argmax(logits))]
        # 温度付きソフトマックス：点数を温度で割ってから exp を取り、合計1の確率に直します。
        # 先に最大値を引いておくのは、exp の計算で数値があふれる（オーバーフローする）のを防ぐためです。
        scores = (logits - logits.max()) / max(temperature, 0.01)
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum()
        return moves[int(rng.choice(len(moves), p=probabilities))]
