# 外部データなしで動作確認するため、短い開始手順＋ランダム合法手の棋譜を作ります。
# この棋譜で予測を学習できても、強い棋士の指し手を学んだことにはなりません。

"""外部棋譜ではない、開発・操作確認用の合法手サンプルを生成します。"""
import random
from pathlib import Path
import cshogi
from src.paths import RECORDS, prepare
from src.game.rules import export_kif, outcome

PREFIXES = [
    "7g7f 3c3d 2g2f 8c8d 2f2e 8d8e 2e2d 2c2d 2h2d 8e8f 8g8f 8b8f",
    "7g7f 3c3d 6g6f 8c8d 6h7h 7a6b 7i7h",
    "7g7f 3c3d 2g2f 4c4d 3i4h 3a3b 5g5f",
    "2g2f 8c8d 2f2e 8d8e 7g7f 3c3d",
    "7g7f 8c8d 2g2f 8d8e 7i7h 3c3d",
    "7g7f 3c3d 6g6f 4c4d 7i6h 3a4b",
]


def create_samples(folder=None, count=12):
    prepare()
    folder = Path(folder) if folder else RECORDS / "samples"
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        board = cshogi.Board()
        moves = []
        # 一部の初期手順がルールに合わない場合は、正常な直前までを使います。
        for usi in PREFIXES[index % len(PREFIXES)].split():
            move = board.move_from_usi(usi)
            if not board.is_legal(move):
                break
            moves.append(usi)
            board.push(move)
        rng = random.Random(700 + index)
        for _ in range(12):
            if outcome(board):
                break
            move = rng.choice(list(board.legal_moves))
            moves.append(cshogi.move_to_usi(move))
            board.push(move)
        path = folder / f"デモ_{index + 1:02d}.kif"
        export_kif(path, moves, ("開発用サンプル先手", "開発用サンプル後手"))
        text = path.read_text()
        path.write_text("# 外部の実戦棋譜ではありません。操作・開発確認用に自動生成。棋力向上は保証しません。\n" + text, encoding="utf-8")
    return sorted(folder.glob("*.kif"))


if __name__ == "__main__":
    paths = create_samples()
    print(f"動作確認用の棋譜を{len(paths)}局作成しました。")

