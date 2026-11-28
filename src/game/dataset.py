"""KIF棋譜の検査・重複排除・対局単位の分割（train/validation/test）・SQLite保存。"""
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path
import cshogi
from cshogi import KIF
from src.paths import DB, RECORDS, prepare
from src.ai.features import move_label, FORMAT_VERSION
from .rules import outcome


# 学習用データベース（SQLite）を開き、まだ表（テーブル）が無ければ作成して接続を返す関数。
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


# KIFファイルの文字コードを自動判別して読み込み、全手に反則がないか検査して局面リストと識別番号を返す関数。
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
                if outcome(board, max_plies=10000):
                    raise ValueError(f"終局後の{number}手目が含まれています。")
                usi = cshogi.move_to_usi(move)
                positions.append((board.sfen(), move_label(move, board.turn), usi))
                normalized.append(usi)
                board.push(move)
            digest = hashlib.sha256((initial + " " + " ".join(normalized)).encode()).hexdigest()
            return initial, positions, digest, encoding
        except UnicodeDecodeError as exc:
            last_error = exc
        except Exception as exc:
            raise ValueError(str(exc)) from exc
    raise ValueError(f"文字コードを判定できません: {last_error}")


# 複数のKIFファイルから重複を除き、「学習8：確認1：テスト1」に対局単位で振り分けてデータベースへ登録する関数。
def import_files(paths, db=DB, copy_sources=False):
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
                    imports_dir = RECORDS / "imports"
                    imports_dir.mkdir(parents=True, exist_ok=True)
                    destination = imports_dir / f"{digest[:10]}_{path.name}"
                    if path.resolve() != destination.resolve():
                        shutil.copy2(path, destination)
                conn.commit()
                result["added"] += 1
                result["positions"] += len(positions)
                result["files"].append({"name": path.name, "encoding": encoding, "split": split, "moves": len(positions)})
            except Exception as exc:
                conn.rollback()
                result["errors"].append({"file": path.name, "reason": str(exc)})
    result["summary"] = summary(db)
    return result


# データベースに登録されている対局数と局面数を「学習・確認・テスト」の区分ごとに集計して返す関数。
def summary(db=DB):
    with connect(db) as conn:
        result = {"games": 0, "positions": 0, "splits": {}}
        for split, games, positions in conn.execute("SELECT split,COUNT(*),SUM(n_moves) FROM games GROUP BY split"):
            result["splits"][split] = {"games": games, "positions": positions}
            result["games"] += games
            result["positions"] += positions
    return result


# 学習を中断・再開したときに「登録されている棋譜の組み合わせが変わっていないか」を確かめる合言葉（ハッシュ）を作る関数。
def fingerprint(db=DB):
    with connect(db) as conn:
        rows = list(conn.execute("SELECT digest,split,n_moves FROM games ORDER BY digest"))
    return hashlib.sha256(json.dumps([FORMAT_VERSION, rows]).encode()).hexdigest()
