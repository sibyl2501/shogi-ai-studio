"""着手の日本語表記・終局判定・駒損得による簡易形勢計算・KIF書き出し。

【このファイルで使う cshogi の約束ごと】
- マス番号：0〜80 の整数。 (筋-1)×9 + (段-1) で、1一=0、1九=8、2一=9 … 9九=80。
- 駒番号：board.pieces[マス番号] に入っている整数。
    下位4ビット（piece & 15）が駒の種類（1=歩 … 8=玉、9=と … 14=龍）、
    16 のビット（piece & 16）が立っていれば後手の駒、0 なら先手の駒です。
- 手番：board.turn が 0 なら先手（BLACK）、1 なら後手（WHITE）。
"""
import cshogi

# 駒の種類番号（piece & 15）→ 表示用の文字。0番は「駒なし」なので空文字にしてあります。
PIECE_NAMES = ["", "歩", "香", "桂", "銀", "角", "飛", "金", "玉", "と", "杏", "圭", "全", "馬", "龍"]
# KIF形式では成香・成桂・成銀を2文字で書くのが一般的なため、盤面表示用とは別に用意しています。
KIF_NAMES = ["", "歩", "香", "桂", "銀", "角", "飛", "金", "玉", "と", "成香", "成桂", "成銀", "馬", "龍"]
# 持ち駒の並び順（cshogi の持ち駒配列と同じ順番：歩・香・桂・銀・金・角・飛）。
HAND_NAMES = ["歩", "香", "桂", "銀", "金", "角", "飛"]
RANKS = "一二三四五六七八九"
FILES = "１２３４５６７８９"

# 盤上の駒番号（角・飛・金の順）と持ち駒配列（金・角・飛の順）ではcshogiの並びが異なります。
# そのため同じ「駒の価値」でも、盤上用と持ち駒用で並びを変えた2つの表を持っています。
#   盤上用：0=なし 1=歩 2=香 3=桂 4=銀 5=角 6=飛 7=金 8=玉(0点) 9=と 10=杏 11=圭 12=全 13=馬 14=龍
BOARD_PIECE_VALUES = (0, 100, 300, 300, 400, 800, 1000, 500, 0,
                      500, 500, 500, 500, 1000, 1200)
#   持ち駒用：歩 香 桂 銀 金 角 飛
HAND_PIECE_VALUES = (100, 300, 300, 400, 500, 800, 1000)
# 形勢グラフの上下の端。勝敗が決まった局面はこの値に張り付けて表示します。
EVALUATION_LIMIT = 3000
# 公式ルールでは「同一局面が4回」現れたときに千日手が成立します。
REPETITION_COUNT = 4


# プログラム内部の指し手データを「７六歩(77)」「５五角打」のような人が読める日本語に変える関数。
def describe_move(board, move):
    square = cshogi.move_to(move)
    # マス番号 = (筋-1)×9 + (段-1) なので、9で割った商が筋、余りが段になります。
    destination = FILES[square // 9] + RANKS[square % 9]
    if cshogi.move_is_drop(move):
        return destination + HAND_NAMES[cshogi.move_drop_hand_piece(move)] + "打"
    origin = cshogi.move_from(move)
    # 指す前の盤面から動かす駒を調べます（& 15 で先手/後手の区別を取り除き、種類だけにする）。
    piece = board.pieces[origin] & 15
    # 末尾の (77) は「7筋7段から動いた」という移動元の記録です（KIF形式の決まり）。
    return destination + KIF_NAMES[piece] + ("成" if cshogi.move_is_promotion(move) else "") + f"({origin // 9 + 1}{origin % 9 + 1})"


# 盤面・持ち駒・手番がすべて同じなら「同一局面」とみなすための比較用の文字列を作る関数。
def position_key(board):
    # SFEN文字列は「盤面 手番 持ち駒 手数」の4つの部分でできています。
    # 最後の「手数」は毎手変わってしまうので、前の3つだけを使います。
    return " ".join(board.sfen().split()[:3])


# 千日手（同一局面4回）が成立しているかを調べ、成立していれば (勝者, 理由) を返す関数（未成立ならNone）。
def repetition_result(board):
    # cshogi の is_draw() は、同じ局面が「1回でも」繰り返されると反応します（2回目で反応）。
    # 公式ルールは4回目なので、ここでは「繰り返しがあるかどうかの目印」としてだけ使い、
    # 実際の回数は自分で数え直します。繰り返しがない普段の局面では数え直しを省けるので速く済みます。
    if board.is_draw() not in (cshogi.REPETITION_DRAW, cshogi.REPETITION_WIN, cshogi.REPETITION_LOSE):
        return None
    key = position_key(board)
    probe = board.copy()  # 元の盤面を壊さないよう、複製した盤面で1手ずつ巻き戻します。
    occurrences = 1       # 今の局面そのものを1回目として数えます。
    # 「同一局面が最初に現れてから今まで、その側の指し手がすべて王手だったか」を先手・後手ごとに記録します。
    gave_only_checks = {cshogi.BLACK: True, cshogi.WHITE: True}
    while probe.history and occurrences < REPETITION_COUNT:
        # 今の局面で手番側が王手されている ＝ 直前に指した側（手番の反対側）が王手をかけた、という意味です。
        mover = 1 - probe.turn
        gave_only_checks[mover] = gave_only_checks[mover] and probe.is_check()
        probe.pop()
        if position_key(probe) == key:
            occurrences += 1
    if occurrences < REPETITION_COUNT:
        return None
    # 連続王手の千日手は、王手をかけ続けた側の反則負けです。
    if gave_only_checks[1 - board.turn]:
        return board.turn, "連続王手の千日手"
    if gave_only_checks[board.turn]:
        return 1 - board.turn, "連続王手の千日手"
    return None, "千日手"


# 対局が終わったか（詰み・千日手・連続王手・手数上限）を調べ、勝者と理由を返す関数（対局中ならNone）。
# 勝者は 0=先手・1=後手・None=引き分け です。
def outcome(board, max_plies=512):
    repetition = repetition_result(board)
    if repetition:
        return repetition
    if board.is_game_over():
        # 合法手が1つもない ＝ 手番側が詰んでいる（将棋ではステイルメイトも負け）ので、相手の勝ちです。
        return 1 - board.turn, "詰み・合法手なし"
    # move_number は「次に指すのが何手目か」なので、ここまでに指した手数は 1 を引いた値です。
    if board.move_number - 1 >= max_plies:
        return None, f"手数上限（{max_plies}手・アプリ規定）"
    return None


# 相手陣へ玉が入ったときに「入玉宣言勝ち（27点法）」の条件を満たしているか判定する関数。
def declaring_win(board):
    return bool(board.is_nyugyoku())


# 盤上の駒と持ち駒の価値を合計し、先手から見てどれだけ駒を得しているかを点数で返す関数。
def material_score(board):
    # piece < 16 なら先手の駒（+）、16以上なら後手の駒（−）として足し合わせます。
    score = sum((1 if piece < 16 else -1) * BOARD_PIECE_VALUES[piece & 15]
                for piece in board.pieces if piece)
    # pieces_in_hand は [先手の持ち駒7種の枚数, 後手の持ち駒7種の枚数] の組です。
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
    # 歩1枚=100点を目安に、差の大きさで言葉を変えています（150点未満は誤差の範囲として互角）。
    if magnitude < 150:
        return score, "互角"
    side = "先手" if score > 0 else "後手"
    if magnitude < 500:
        return score, f"{side}やや有利"
    if magnitude < 1200:
        return score, f"{side}有利"
    return score, f"{side}優勢"


# 終局理由と勝者から、KIFの最終行に書く決まった言葉（投了・詰み・千日手など）を選ぶ関数。
def kif_ending(result, side_to_move):
    winner, reason = result
    if reason == "投了":
        return "投了"
    if reason == "千日手":
        return "千日手"
    if reason == "連続王手の千日手":
        # KIFの「反則勝ち」は手番側の勝ち（直前の相手の手が反則）、「反則負け」は手番側の負けを表します。
        return "反則勝ち" if winner == side_to_move else "反則負け"
    if reason.startswith("手数上限"):
        return "中断"
    if reason == "入玉宣言（27点法）":
        return "入玉勝ち"
    return "詰み" if winner is not None else "中断"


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
        # 保存前にも1手ずつ合法か確かめ、壊れた棋譜ファイルを作らないようにしています。
        if not board.is_legal(move):
            raise ValueError(f"{index}手目が不正です: {usi}")
        # 消費時間は記録していないため、KIF形式の欄だけを 0 で埋めています。
        lines.append(f"{index:4d} {describe_move(board, move)}   ( 0:00/00:00:00)")
        board.push(move)
    if result:
        winner, reason = result
        lines.append(f"{len(moves) + 1:4d} {kif_ending(result, board.turn)}")
        if winner is not None:
            lines.append(f"まで{len(moves)}手で{'先手' if winner == 0 else '後手'}の勝ち")
        lines.append(f"* 終了理由：{reason}")
    else:
        lines.append(f"{len(moves) + 1:4d} 中断")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
