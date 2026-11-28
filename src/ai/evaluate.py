"""【6/6】未使用棋譜（test区分）での正解率計測と、モデル同士の比較対局。

- test モード ：学習にも確認にも使っていない棋譜で「次の一手をどれくらい当てられるか」を測ります。
- match モード：2つのモデルを実際に対局させて勝ち負けを数えます。
正解率が高いことと、対局で強いことは別の話なので、両方を見るのがおすすめです。
"""
import argparse
import time
from datetime import datetime
from pathlib import Path
import cshogi
import numpy as np
import torch
from src.paths import DB, REPORTS, atomic_json, prepare, default_threads
from src.game.dataset import fingerprint
from src.game.rules import outcome, declaring_win
from .model import load_model
from .predict import Player
from .train import PositionStore, evaluate, emit


# 2つのAIに「同じ4手目」から先手・後手を交代して戦わせ、勝敗数や勝率を集計して返す関数。
def compare(model_a, model_b, games=6, max_plies=256, seed=2026, stop_file=None):
    if games < 2 or games % 2:
        raise ValueError("比較対局の局数は2以上の偶数にしてください。")
    torch.set_num_threads(default_threads())
    a, b = Player(model_a), Player(model_b)
    results = []
    started = time.monotonic()
    for game_index in range(games):
        if stop_file and Path(stop_file).exists():
            break
        # 毎局同じ初手から始めると同じ対局ばかりになるため、最初の4手をランダムに決めます。
        # game_index // 2 を種にするので、2局ずつ同じ開始局面になり、先後を入れ替えて公平に比べられます。
        opening_rng = np.random.default_rng(seed + game_index // 2)
        board = cshogi.Board()
        opening = []
        for _ in range(4):
            moves = list(board.legal_moves)
            move = moves[int(opening_rng.integers(len(moves)))]
            opening.append(cshogi.move_to_usi(move))
            board.push(move)
        a_color = game_index % 2  # 偶数局目はAが先手、奇数局目はAが後手
        rng = np.random.default_rng(seed + 100_000 + game_index)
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
            # 温度0.6で少しばらつかせます（0だと同じ開始局面からは毎回まったく同じ対局になるため）。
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
    wins = sum(r["winner"] == "a" for r in results)
    losses = sum(r["winner"] == "b" for r in results)
    draws = len(results) - wins - losses
    return {"model_a": str(model_a), "model_b": str(model_b), "games": results,
            "wins": wins, "losses": losses, "draws": draws, "completed": len(results), "requested": games,
            "win_rate": wins / len(results) if results else None,
            "score_rate": (wins + 0.5 * draws) / len(results) if results else None,
            "seed": seed, "max_plies": max_plies, "temperature": 0.6,
            "elapsed_seconds": time.monotonic() - started,
            "note": "学習を伴わない比較対局。4手の共通開始手順＋先後交代、手数上限は引き分け。少数局では参考値です。"}


# コマンドライン引数に応じて「未使用棋譜でのテスト採点」または「AI同士の比較対局」を実行し、結果を保存する入口の関数。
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
        torch.set_num_threads(default_threads())
        stopping = (lambda: Path(args.stop_file).exists()) if args.stop_file else None
        if args.mode == "test":
            model, metadata = load_model(args.model_a)
            store = PositionStore(args.db, "test")
            if not len(store):
                raise ValueError("テスト用の棋譜がありません。異なる棋譜を3局以上読み込んでください。")
            try:
                metrics = evaluate(model, store, stop=stopping)
            finally:
                store.close()
            if metrics is None:
                emit("evaluation_stopped", mode="test")
                return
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
