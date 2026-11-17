import cshogi

PIECE_NAMES = ["", "歩", "香", "桂", "銀", "角", "飛", "金", "玉", "と", "杏", "圭", "全", "馬", "龍"]
KIF_NAMES = ["", "歩", "香", "桂", "銀", "角", "飛", "金", "玉", "と", "成香", "成桂", "成銀", "馬", "龍"]
HAND_NAMES = ["歩", "香", "桂", "銀", "金", "角", "飛"]
RANKS = "一二三四五六七八九"
FILES = "１２３４５６７８９"


def describe_move(board, move):
    square = cshogi.move_to(move)
    destination = FILES[square // 9] + RANKS[square % 9]
    if cshogi.move_is_drop(move):
        return destination + HAND_NAMES[cshogi.move_drop_hand_piece(move)] + "打"
    origin = cshogi.move_from(move)
    piece = board.pieces[origin] & 15
    return destination + KIF_NAMES[piece] + ("成" if cshogi.move_is_promotion(move) else "") + f"({origin // 9 + 1}{origin % 9 + 1})"


def outcome(board, max_plies=512):
    """(勝者の色またはNone, 終了理由)を返します。未終局ならNoneです。"""
    repetition = board.is_draw()
    if repetition == cshogi.REPETITION_DRAW:
        return None, "千日手"
    if repetition == cshogi.REPETITION_WIN:
        return board.turn, "連続王手の千日手"
    if repetition == cshogi.REPETITION_LOSE:
        return 1 - board.turn, "連続王手の千日手"
    if board.is_game_over():
        return 1 - board.turn, "詰み・合法手なし"
    if board.move_number - 1 >= max_plies:
        return None, f"手数上限（{max_plies}手・アプリ規定）"
    return None


def declaring_win(board):
    # cshogiの27点法：先手28点・後手27点など、規定の全条件を満たす場合。
    return bool(board.is_nyugyoku())


def export_kif(path, moves, names=("人間", "将棋AI"), result=None, initial_sfen=None):
    from pathlib import Path
    from datetime import datetime
    board = cshogi.Board(initial_sfen) if initial_sfen else cshogi.Board()
    if initial_sfen and initial_sfen != cshogi.STARTING_SFEN:
        raise ValueError("KIF保存は平手初期局面からの棋譜に対応しています。")
    lines = ["# 将棋AI Studio / UTF-8", f"開始日時：{datetime.now():%Y/%m/%d %H:%M:%S}",
             "手合割：平手", f"先手：{names[0]}", f"後手：{names[1]}", "手数----指手---------消費時間--"]
    for index, usi in enumerate(moves, 1):
        move = board.move_from_usi(usi)
        if not board.is_legal(move):
            raise ValueError(f"{index}手目が不正です: {usi}")
        lines.append(f"{index:4d} {describe_move(board, move)}   ( 0:00/00:00:00)")
        board.push(move)
    if result:
        winner, reason = result
        if reason == "投了":
            ending = "投了"
        elif reason == "千日手":
            ending = "千日手"
        elif reason.startswith("手数上限"):
            ending = "中断"
        elif reason == "入玉宣言（27点法）":
            ending = "入玉勝ち"
        else:
            ending = "詰み" if winner is not None else "中断"
        lines.append(f"{len(moves) + 1:4d} {ending}")
        if winner is not None:
            lines.append(f"まで{len(moves)}手で{'先手' if winner == 0 else '後手'}の勝ち")
        lines.append(f"* 終了理由：{reason}")
    else:
        lines.append(f"{len(moves) + 1:4d} 中断")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
