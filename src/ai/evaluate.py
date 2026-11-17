# 【読む順番 6/6】学習の成果を、棋譜との一致率または実際の比較対局で確認します。
# 予測正解率と勝率は別の指標です。比較対局も少数局ではばらつきが大きくなります。

"""未知の棋譜での正解率と、モデル同士の比較対局。"""
import argparse
import json
import time
from pathlib import Path
from datetime import datetime
import cshogi
import numpy as np
import torch
from src.paths import DB, REPORTS, atomic_json, prepare
from src.game.dataset import fingerprint
from src.game.rules import outcome, declaring_win
from .model import load_model
from .predict import Player
from .train import PositionStore, evaluate, emit


# Aの先後を交互にし、2局ごとに同じ4手の開始手順を使います。
# 開始局面や先後の差をある程度そろえる比較です。対局中に重みの更新はしません。
def compare(model_a, model_b, games=6, max_plies=256, seed=2026, stop_file=None):
    if games < 2 or games % 2:
        raise ValueError("比較対局の局数は2以上の偶数にしてください。")
    torch.set_num_threads(2)
    a, b = Player(model_a), Player(model_b)
    results = []
    started = time.monotonic()
    for game_index in range(games):
        if stop_file and Path(stop_file).exists():
            break
        # 同じ開始局面から先後を入れ替えて1組ずつ比較します。
        opening_rng = np.random.default_rng(seed + game_index // 2)
        board = cshogi.Board()
        opening = []
        for _ in range(4):
            moves = list(board.legal_moves)
            move = moves[int(opening_rng.integers(len(moves)))]
            opening.append(cshogi.move_to_usi(move))
            board.push(move)
        a_color = game_index % 2
        rng = np.random.default_rng(seed + game_index // 2)
        record = None
        while not record:
            if stop_file and Path(stop_file).exists():
                break
            record = outcome(board, max_plies)
            if record:
                break
            if declaring_win(board):
                record = board.turn, "入玉宣言（27点法）"
                break
            player = a if board.turn == a_color else b
            move = player.choose(board, rng, temperature=0.6)
            if move is None or not board.is_legal(move):
                raise ValueError("比較対局で不正な指し手が発生しました。")
            board.push(move)
            if board.move_number % 16 == 0:
                emit("match_progress", game=game_index + 1, games=games, ply=board.move_number - 1)
        if not record:
            break
        winner, reason = record
        result = "draw" if winner is None else "a" if winner == a_color else "b"
        results.append({"game": game_index + 1, "a_color": a_color, "winner": result, "reason": reason,
                        "plies": board.move_number - 1, "opening": opening,
                        "moves": [cshogi.move_to_usi(move) for move in board.history]})
        emit("game", game=game_index + 1, games=games, result=result, reason=reason, plies=board.move_number - 1)
    # boolは合計時にTrue=1/False=0として数えられます。
    # win_rateは勝ち/全完了局、score_rateは(勝ち+0.5×引き分け)/全完了局です。
    # 停止時の未完了局は分母に入れず、未対局ならNoneを返します。
    wins = sum(r["winner"] == "a" for r in results)
    losses = sum(r["winner"] == "b" for r in results)
    draws = len(results) - wins - losses
    report = {"model_a": str(model_a), "model_b": str(model_b), "games": results,
              "wins": wins, "losses": losses, "draws": draws, "completed": len(results), "requested": games,
              "win_rate": wins / len(results) if results else None,
              "score_rate": (wins + 0.5 * draws) / len(results) if results else None,
              "seed": seed, "max_plies": max_plies, "temperature": 0.6,
              "elapsed_seconds": time.monotonic() - started,
              "note": "学習を伴わない比較対局。4手の共通開始手順＋先後交代、手数上限は引き分け。少数局では参考値です。"}
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("test", "match"), required=True)
    parser.add_argument("--model-a", required=True)
    parser.add_argument("--model-b", default="random")
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--max-plies", type=int, default=256)
    parser.add_argument("--db", default=str(DB))
    parser.add_argument("--stop-file")
    args = parser.parse_args()
    try:
        prepare()
        torch.set_num_threads(2)
        if args.mode == "test":
            model, metadata = load_model(args.model_a)
            # 学習・途中確認に使っていないtest区分だけを読みます。
            # モデルや設定をtest結果に合わせて何度も選び直すと、独立した最終評価ではなくなります。
            store = PositionStore(args.db, "test")
            if not len(store):
                raise ValueError("テスト用の棋譜がありません。異なる棋譜を3局以上読み込んでください。")
            try:
                metrics = evaluate(model, store)
            finally:
                store.close()
            report = {"mode": "test", "model": args.model_a, "metadata": metadata, "metrics": metrics, "data_hash": fingerprint(args.db)}
        else:
            report = compare(args.model_a, args.model_b, args.games, args.max_plies, stop_file=args.stop_file)
            report["mode"] = "match"
        path = REPORTS / f"evaluation_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
        atomic_json(path, report)
        emit("evaluation", report=report, path=str(path))
    except Exception as exc:
        emit("error", message=str(exc))
        raise


if __name__ == "__main__":
    main()

