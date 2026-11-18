"""既存のモデルファイルから、画面で選べるモデルと表示名を作ります。"""

import re


# 学習の開始日時が実行IDです。再開しても同じIDを使うので、回数違いを1組にできます。
RUN_ID = r"\d{8}_\d{6}_\d{6}"
TRAINING_MODEL = re.compile(rf"({RUN_ID})_(?:e(\d+)|paused)")
SELFPLAY_MODEL = re.compile(rf"selfplay_({RUN_ID})_g(\d+)")
INITIAL_MODEL = re.compile(r"00_未学習_(?:w(\d+)_b(\d+)_)?seed(\d+)")


def run_date(run_id):
    date, time, _ = run_id.split("_")
    return f"{date[:4]}/{date[4:6]}/{date[6:]} {time[:2]}:{time[2:4]}:{time[4:]}"


def model_entry(path):
    """ファイルを開かずに、実行の識別子・進み具合・表示名を返します。"""
    if match := TRAINING_MODEL.fullmatch(path.stem):
        run_id, epoch = match.groups()
        # 完了した回を優先します。1回も完了していないときは中断時点のモデルが候補になります。
        progress = f"{int(epoch)}回" if epoch else "中断時点"
        return run_id, int(epoch) if epoch else -1, f"棋譜学習・{progress}｜{run_date(run_id)}"
    if match := SELFPLAY_MODEL.fullmatch(path.stem):
        run_id, generation = match.groups()
        return f"selfplay_{run_id}", int(generation), f"自己対局学習・第{int(generation)}世代｜{run_date(run_id)}"
    if match := INITIAL_MODEL.fullmatch(path.stem):
        width, blocks, seed = match.groups()
        # 幅・ブロック数を省いた旧来の名前は、起動時に作る幅48・2ブロックのモデルです。
        return path.name, 0, f"未学習モデル｜幅{width or 48}・{blocks or 2}ブロック・seed {seed}"
    if path.stem.startswith("01_"):
        return path.name, 0, "デモ棋譜で学習済み（動作確認用）"
    return path.name, 0, path.stem


def model_choices(directory):
    latest = {}
    groups = {}
    for path in sorted(directory.glob("*.pt")):
        group, step, label = model_entry(path)
        groups[str(path)] = group
        if group not in latest or step > latest[group][0]:
            latest[group] = (step, str(path), label)
    # 選択済みのモデルが一覧から外れたとき、同じ学習の最新モデルへ選択を引き継げます。
    replacements = {path: latest[group][1] for path, group in groups.items()}
    return [(path, label) for _, path, label in latest.values()], replacements
