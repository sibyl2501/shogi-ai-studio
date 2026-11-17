import numpy as np
import torch
from .features import encode_board, legal_moves_and_labels
from .model import load_model


class Player:
    def __init__(self, path=None):
        self.model = None
        self.metadata = {"kind": "random", "label": "合法手ランダム"}
        if path and str(path) != "random":
            self.model, self.metadata = load_model(path)

    def choose(self, board, rng=None, temperature=0.0):
        rng = rng or np.random.default_rng(0)
        moves, labels = legal_moves_and_labels(board)
        if not moves:
            return None
        if self.model is None:
            return moves[int(rng.integers(len(moves)))]
        with torch.inference_mode():
            x = torch.from_numpy(encode_board(board)).unsqueeze(0)
            logits = self.model(x)[0, labels].numpy().astype(np.float64)
        if not np.isfinite(logits).all():
            raise ValueError("モデルが正常な数値を出力しませんでした。")
        if temperature <= 0:
            return moves[int(np.argmax(logits))]
        scores = (logits - logits.max()) / max(temperature, 0.01)
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum()
        return moves[int(rng.choice(len(moves), p=probabilities))]
