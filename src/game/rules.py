"""着手の日本語表記・終局判定・駒損得による簡易形勢計算・KIF書き出し。"""
import cshogi

PIECE_NAMES = ["", "歩", "香", "桂", "銀", "角", "飛", "金", "玉", "と", "杏", "圭", "全", "馬", "龍"]
KIF_NAMES = ["", "歩", "香", "桂", "銀", "角", "飛", "金", "玉", "と", "成香", "成桂", "成銀", "馬", "龍"]
HAND_NAMES = ["歩", "香", "桂", "銀", "金", "角", "飛"]
RANKS = "一二三四五六七八九"
FILES = "１２３４５６７８９"

# 盤上の駒番号（角・飛・金の順）と持ち駒配列（金・角・飛の順）ではcshogiの並びが異なります。
BOARD_PIECE_VALUES = (0, 100, 300, 300, 400, 800, 1000, 500, 0,
                      500, 500, 500, 500, 1000, 1200)
HAND_PIECE_VALUES = (100, 300, 300, 400, 500, 800, 1000)
EVALUATION_LIMIT = 3000


# プログラム内部の指し手データを「７六歩(77)」「５五角打」のような人が読める日本語に変える関数。
def describe_move(board, move):
    square = cshogi.move_to(move)
    destination = FILES[square // 9] + RANKS[square % 9]
    if cshogi.move_is_drop(move):
        return destination + HAND_NAMES[cshogi.move_drop_hand_piece(move)] + "打"
    origin = cshogi.move_from(move)
    piece = board.pieces[origin] & 15
    return destination + KIF_NAMES[piece] + ("成" if cshogi.move_is_promotion(move) else "") + f"({origin // 9 + 1}{origin % 9 + 1})"


# 対局が終わったか（詰み・千日手・連続王手・手数上限）を調べ、勝者と理由を返す関数（対局中ならNone）。
def outcome(board, max_plies=512):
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


# 相手陣へ玉が入ったときに「入玉宣言勝ち（27点法）」の条件を満たしているか判定する関数。
def declaring_win(board):
    return bool(board.is_nyugyoku())


# 盤上の駒と持ち駒の価値を合計し、先手から見てどれだけ駒を得しているかを点数で返す関数。
def material_score(board):
    score = sum((1 if piece < 16 else -1) * BOARD_PIECE_VALUES[piece & 15]
                for piece in board.pieces if piece)
    for color, hand in enumerate(board.pieces_in_hand):
        score += (1 if color == 0 else -1) * sum(n * v for n, v in zip(hand, HAND_PIECE_VALUES))
    return score


# 駒の損得や終局結果から、形勢グラフ用の点数と「互角／先手有利」などの分かりやすい言葉を返す関数。
def position_evaluation(board, result=None):
    if result is not None:
        winner, reason = result
        if winner == 0:
            return EVALUATION_LIMIT, "先手勝ち"
        if winner == 1:
            return -EVALUATION_LIMIT, "後手勝ち"
        return 0, "指し直し" if reason == "千日手" else "引き分け"
    score = material_score(board)
    magnitude = abs(score)
    if magnitude < 150:
        return score, "互角"
    side = "先手" if score > 0 else "後手"
    if magnitude < 500:
        return score, f"{side}やや有利"
    if magnitude < 1200:
        return score, f"{side}有利"
    return score, f"{side}優勢"


# 指し手の記録を最初からルール確認しつつ再生し、一般的なKIF形式の棋譜ファイルとして保存する関数。
def export_kif(path, moves, names=("人間", "将棋AI"), result=None, initial_sfen=None):
    from datetime import datetime
    from pathlib import Path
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
