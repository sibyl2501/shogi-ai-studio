"""KIF棋譜の検査・重複排除・対局単位の分割（train/validation/test）・SQLite保存。

【データベースの中身（data/positions.sqlite3）】
- games 表    ：1行＝1局。digest（指し手列から作った識別番号）で同じ棋譜の二重登録を防ぎます。
                 split 列に train（学習用）/ validation（確認用）/ test（テスト用）のどれに使うかを記録します。
- positions 表：1行＝1局面。「その局面（sfen）」と「棋譜で実際に指された手（action / usi）」の組です。
                 AIはこの組を大量に見て「この局面ならこの手」を学習します。
"""
import hashlib
import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
import cshogi
from cshogi import KIF
from src.paths import DB, RECORDS, prepare
from src.ai.features import move_label, FORMAT_VERSION
from .rules import outcome


# 学習用データベース（SQLite）を開き、まだ表（テーブル）が無ければ作成して接続を返す関数。
def connect(db=DB):
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    # timeout=30：別の処理が書き込み中でも、最大30秒は待ってからエラーにします。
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
    # 日本の棋譜ソフトは UTF-8 と Shift-JIS（Windows版の CP932）のどちらかで保存することが多いため、順に試します。
    # utf-8-sig は、先頭に BOM（目に見えない印）が付いた UTF-8 も読めるようにする指定です。
    for encoding in ("utf-8-sig", "cp932", "shift_jis"):
        try:
            text = raw.decode(encoding)
            parser = KIF.Parser.parse_str(text)
            # cshogi のバージョンにより、読み込み結果がリスト・辞書・オブジェクトのどれかで返るため、すべてに対応します。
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
                # 千日手や詰みで終わった後にさらに手が続いている棋譜は、記録の誤りとして除外します。
                # max_plies=10000 は「手数上限では止めない」という意味です（実戦棋譜を手数で切らないため）。
                if outcome(board, max_plies=10000):
                    raise ValueError(f"終局後の{number}手目が含まれています。")
                usi = cshogi.move_to_usi(move)
                # 「指す前の局面」と「指した手」の組を保存します。学習ではこの局面を見せて、この手を当てさせます。
                positions.append((board.sfen(), move_label(move, board.turn), usi))
                normalized.append(usi)
                board.push(move)
            # 指し手列そのものから SHA-256 の識別番号を作るので、ファイル名や文字コードが違っても同じ棋譜なら同じ番号になります。
            digest = hashlib.sha256((initial + " " + " ".join(normalized)).encode()).hexdigest()
            return initial, positions, digest, encoding
        except UnicodeDecodeError as exc:
            # この文字コードでは読めなかったので、次の文字コードを試します。
            last_error = exc
        except Exception as exc:
            # 文字は読めたが棋譜の中身に問題がある場合は、別の文字コードを試しても無駄なのですぐ失敗にします。
            raise ValueError(str(exc)) from exc
    raise ValueError(f"文字コードを判定できません: {last_error}")


# 複数のKIFファイルから重複を除き、「学習8：確認1：テスト1」に対局単位で振り分けてデータベースへ登録する関数。
def import_files(paths, db=DB, copy_sources=False):
    prepare()
    result = {"added": 0, "duplicate": 0, "positions": 0, "errors": [], "files": []}
    # closing(...)：処理が終わったら必ずデータベース接続を閉じます。
    # （sqlite3 の接続を with で使うだけでは「保存の確定」しかされず、接続は開いたまま残るためです。）
    with closing(connect(db)) as conn:
        for path in paths:
            path = Path(path)
            try:
                initial, positions, digest, encoding = read_kif(path)
                if conn.execute("SELECT 1 FROM games WHERE digest=?", (digest,)).fetchone():
                    result["duplicate"] += 1
                    continue
                counts = dict(conn.execute("SELECT split,COUNT(*) FROM games GROUP BY split"))
                # 最初の3局は学習・確認・テストに1局ずつ配り、少ない棋譜でもすべての区分が空にならないようにします。
                if not counts.get("train"):
                    split = "train"
                elif not counts.get("validation"):
                    split = "validation"
                elif not counts.get("test"):
                    split = "test"
                else:
                    # 4局目以降は識別番号の先頭8文字を数値にして10で割った余りで振り分けます（0=テスト、1=確認、残り=学習）。
                    # 同じ棋譜は何度読み込んでも必ず同じ区分になるので、テスト用の棋譜が学習に混ざる心配がありません。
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
                # 1局ごとに確定させるので、途中のファイルでエラーが出ても、それまでに登録した棋譜は残ります。
                conn.commit()
                result["added"] += 1
                result["positions"] += len(positions)
                result["files"].append({"name": path.name, "encoding": encoding, "split": split, "moves": len(positions)})
            except Exception as exc:
                # この1局の登録途中の内容だけを取り消し、理由を記録して次のファイルへ進みます。
                conn.rollback()
                result["errors"].append({"file": path.name, "reason": str(exc)})
    result["summary"] = summary(db)
    return result


# データベースに登録されている対局数と局面数を「学習・確認・テスト」の区分ごとに集計して返す関数。
def summary(db=DB):
    with closing(connect(db)) as conn:
        result = {"games": 0, "positions": 0, "splits": {}}
        for split, games, positions in conn.execute("SELECT split,COUNT(*),SUM(n_moves) FROM games GROUP BY split"):
            result["splits"][split] = {"games": games, "positions": positions}
            result["games"] += games
            result["positions"] += positions
    return result


# 学習を中断・再開したときに「登録されている棋譜の組み合わせが変わっていないか」を確かめる合言葉（ハッシュ）を作る関数。
def fingerprint(db=DB):
    with closing(connect(db)) as conn:
        rows = list(conn.execute("SELECT digest,split,n_moves FROM games ORDER BY digest"))
    # FORMAT_VERSION も混ぜておくと、特徴量の作り方を変えたときに古い再開データを使わずに済みます。
    return hashlib.sha256(json.dumps([FORMAT_VERSION, rows]).encode()).hexdigest()
