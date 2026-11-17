# 棋譜ファイルを「入力局面SFEN＋正解手の整数ラベル」に変換し、SQLiteへ保存します。
# SFENは盤面・手番・持ち駒等を文字列で表す形式、USIは7g7f等の着手表記、KIFは棋譜ファイルです。
# AIの学習用には対局の最終結果ではなく、各手を指す直前の局面とその着手を保存します。

"""棋譜を検査してSQLiteへ保存します。全局面をメモリへ載せません。"""
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path
import cshogi
from cshogi import KIF
from src.paths import DB, RECORDS, prepare
from src.ai.features import move_label, FORMAT_VERSION


# gamesは対局単位の情報、positionsはその対局内の各局面です。
# 外部キーgame_idで結び付け、検索用インデックスで対局に属する局面を探しやすくします。
# SQLの?には別引数で値を渡します。文字列連結でSQLを作らない書き方です。
def connect(db=DB):
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db, timeout=30)
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS games (
            id INTEGER PRIMARY KEY, digest TEXT UNIQUE NOT NULL, source TEXT NOT NULL,
            split TEXT NOT NULL, n_moves INTEGER NOT NULL, initial_sfen TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS positions (
            id INTEGER PRIMARY KEY, game_id INTEGER REFERENCES games(id),
            sfen TEXT NOT NULL, action INTEGER NOT NULL, usi TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS positions_game ON positions(game_id);
    """)
    return conn


# 文字コードを順に試して読みますが、合法性の問題を文字コードの問題として隠しません。
# 各手をcshogiで検証し、push前の盤面と手をセットにしてから次の局面へ進みます。
def read_kif(path):
    raw = Path(path).read_bytes()
    last_error = None
    for encoding in ("utf-8-sig", "cp932", "shift_jis"):
        try:
            text = raw.decode(encoding)
            parser = KIF.Parser.parse_str(text)
            if isinstance(parser, list):
                if len(parser) != 1:
                    raise ValueError("1ファイルに複数対局が含まれています。")
                parser = parser[0]
            moves = parser["moves"] if isinstance(parser, dict) else parser.moves
            initial = (parser.get("sfen") if isinstance(parser, dict) else getattr(parser, "sfen", None)) or cshogi.STARTING_SFEN
            board = cshogi.Board(initial)
            if board.sfen() != cshogi.STARTING_SFEN:
                raise ValueError("初版は平手初期局面からの棋譜に対応しています。")
            if not moves:
                raise ValueError("指し手がありません。")
            positions = []
            normalized = []
            for number, move in enumerate(moves, 1):
                if isinstance(move, str):
                    move = board.move_from_usi(move)
                if not board.is_legal(move):
                    raise ValueError(f"{number}手目が不正です。")
                # 終局後に指し継いだ棋譜を学習へ入れません。
                from .rules import outcome
                if outcome(board, max_plies=10000):
                    raise ValueError(f"終局後の{number}手目が含まれています。")
                usi = cshogi.move_to_usi(move)
                positions.append((board.sfen(), move_label(move, board.turn), usi))
                normalized.append(usi)
                board.push(move)
            # SHA-256ハッシュは内容に対応する識別値です。ファイル名が違っても同じ指し手列なら同じ値です。
            # 文字コードや書式の違いではなく、初期局面と指し手の並びで重複を検出します。
            digest = hashlib.sha256((initial + " " + " ".join(normalized)).encode()).hexdigest()
            return initial, positions, digest, encoding
        except UnicodeDecodeError as exc:
            last_error = exc
        except Exception as exc:
            # 正しく復号できた棋譜の構文・合法性エラーは文字コードを変えて隠しません。
            raise ValueError(str(exc)) from exc
    raise ValueError(f"文字コードを判定できません: {last_error}")


def import_files(paths, db=DB, copy_sources=True):
    prepare()
    result = {"added": 0, "duplicate": 0, "positions": 0, "errors": [], "files": []}
    with connect(db) as conn:
        for path in paths:
            path = Path(path)
            try:
                initial, positions, digest, encoding = read_kif(path)
                if conn.execute("SELECT 1 FROM games WHERE digest=?", (digest,)).fetchone():
                    result["duplicate"] += 1
                    continue
                # 既存対局の区分を変更しないため、追加学習でも評価対局を保持します。
                # 学習・確認・テストは「対局単位」で分けます。
                # 同じ対局の隣り合う局面を別区分に入れると、似た局面が評価側に漏れ、精度を高く見積もりやすいためです。
                # 最初の3局は各区分を確保し、その後はハッシュの余りでおおむね8:1:1に分配します。
                # 既存対局の区分は固定です。ただし異なる対局間で同じ局面が現れる可能性はあります。
                counts = dict(conn.execute("SELECT split,COUNT(*) FROM games GROUP BY split"))
                if not counts.get("train"):
                    split = "train"
                elif not counts.get("validation"):
                    split = "validation"
                elif not counts.get("test"):
                    split = "test"
                else:
                    bucket = int(digest[:8], 16) % 10
                    split = "test" if bucket == 0 else "validation" if bucket == 1 else "train"
                cursor = conn.execute("INSERT INTO games(digest,source,split,n_moves,initial_sfen) VALUES(?,?,?,?,?)",
                                      (digest, path.name, split, len(positions), initial))
                conn.executemany("INSERT INTO positions(game_id,sfen,action,usi) VALUES(?,?,?,?)",
                                 ((cursor.lastrowid, *row) for row in positions))
                if copy_sources:
                    destination = RECORDS / "imports" / f"{digest[:10]}_{path.name}"
                    if path.resolve() != destination.resolve():
                        shutil.copy2(path, destination)
                # 1局分が正常に保存できた段階で確定します。例外時はrollbackでその局のDB変更を戻します。
                # DBのトランザクションは棋譜ファイルのコピーまでは巻き戻しません。
                conn.commit()
                result["added"] += 1
                result["positions"] += len(positions)
                result["files"].append({"name": path.name, "encoding": encoding, "split": split, "moves": len(positions)})
            except Exception as exc:
                conn.rollback()
                result["errors"].append({"file": path.name, "reason": str(exc)})
    result["summary"] = summary(db)
    return result


def summary(db=DB):
    with connect(db) as conn:
        result = {"games": 0, "positions": 0, "splits": {}}
        for split, games, positions in conn.execute("SELECT split,COUNT(*),SUM(n_moves) FROM games GROUP BY split"):
            result["splits"][split] = {"games": games, "positions": positions}
            result["games"] += games
            result["positions"] += positions
    return result


# ファイル全体ではなく、棋譜のハッシュ・区分・手数・形式バージョンを並べて識別値にします。
# 学習再開時にデータの組合せや区分が変わっていないか確認するために使います。
def fingerprint(db=DB):
    with connect(db) as conn:
        rows = list(conn.execute("SELECT digest,split,n_moves FROM games ORDER BY digest"))
    return hashlib.sha256(json.dumps([FORMAT_VERSION, rows]).encode()).hexdigest()

