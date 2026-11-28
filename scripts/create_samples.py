"""外部棋譜を使わない、開発・動作確認用の合法手サンプル生成スクリプト。"""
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


# 短い序盤手順とランダムな合法手を組み合わせて、動作確認用のミニ棋譜KIFを指定局数だけ作る関数。
def create_samples(folder=None, count=12):
    prepare()
    folder = Path(folder) if folder else RECORDS / "samples"
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        board = cshogi.Board()
        moves = []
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
        text = path.read_text(encoding="utf-8")
        path.write_text("# 外部の実戦棋譜ではありません。操作・開発確認用に自動生成。棋力向上は保証しません。\n" + text, encoding="utf-8")
    return sorted(folder.glob("*.kif"))


if __name__ == "__main__":
    paths = create_samples()
    print(f"動作確認用の棋譜を{len(paths)}局作成しました。")
