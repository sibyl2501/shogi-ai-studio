"""【2/6】方策専用の小さな残差CNN（ShogiPolicy）と、モデルファイルの保存・読込・一覧集約。"""
import re
import torch
from torch import nn
from .features import CHANNELS, ACTION_PLANES, FORMAT_VERSION

DEFAULT_CONFIG = {"width": 48, "blocks": 2}

RUN_ID = r"\d{8}_\d{6}_\d{6}"
TRAINING_MODEL = re.compile(rf"({RUN_ID})_(?:e(\d+)|paused)")
SELFPLAY_MODEL = re.compile(rf"selfplay_({RUN_ID})_g(\d+)")
INITIAL_MODEL = re.compile(r"00_未学習_(?:w(\d+)_b(\d+)_)?seed(\d+)")


# 周囲3×3マスの駒のつながりを読み取り、元の情報に足し合わせるAI内部の1ブロック部品。
class ResidualBlock(nn.Module):
    # 畳み込み層と正規化層（GroupNorm）を2段重ねたブロックを組み立てる初期化処理。
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
        )

    # 入力された特徴に入力変化分を足し、負の値を0に整えて次の層へ渡す計算処理。
    def forward(self, x):
        return torch.relu(x + self.body(x))


# 盤面の数字シートを受け取り、全13,689通りの指し手に「どれくらい指したいか（点数）」をつけるAI本体。
class ShogiPolicy(nn.Module):
    # 指定された幅（width）とブロック数（blocks）に合わせてAIの神経回路を組み立てる初期化処理。
    def __init__(self, width=48, blocks=2):
        super().__init__()
        if width < 8 or width % 8 or not 1 <= blocks <= 8:
            raise ValueError("widthは8の倍数、blocksは1〜8にしてください。")
        self.config = {"width": width, "blocks": blocks}
        self.stem = nn.Sequential(nn.Conv2d(CHANNELS, width, 3, padding=1, bias=False), nn.GroupNorm(8, width), nn.ReLU())
        self.body = nn.Sequential(*(ResidualBlock(width) for _ in range(blocks)))
        self.policy_head = nn.Conv2d(width, ACTION_PLANES, 1)

    # 盤面データ(B,42,9,9)から全候補手の点数(B,13689)を計算して出力する処理。
    def forward(self, x):
        return self.policy_head(self.body(self.stem(x))).flatten(1)


# AIの重みデータと構造・説明メモをセットにして、壊れないよう仮ファイル経由で .pt ファイルへ保存する関数。
def save_model(path, model, metadata):
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save({"format_version": FORMAT_VERSION, "config": model.config,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "metadata": metadata}, temporary)
    temporary.replace(path)


# 保存済みの .pt ファイルからAIの構造と重みを復元し、すぐ推論できる状態にして返す関数。
def load_model(path):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle.get("format_version") != FORMAT_VERSION:
        raise ValueError("モデルの形式がこのアプリと一致しません。")
    model = ShogiPolicy(**bundle["config"])
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    return model, bundle.get("metadata", {})


# ファイル名に含まれる実行ID（20261118_203042_...）を「2026/11/18 20:30:42」の日時表示に整える関数。
def run_date(run_id):
    date, time, _ = run_id.split("_")
    return f"{date[:4]}/{date[4:6]}/{date[6:]} {time[:2]}:{time[2:4]}:{time[4:]}"


# モデルファイルを開かずに、ファイル名だけから「どの学習か・何回進んだか・画面に出す名前」を判定する関数。
def model_entry(path):
    if match := TRAINING_MODEL.fullmatch(path.stem):
        run_id, epoch = match.groups()
        progress = f"{int(epoch)}回" if epoch else "中断時点"
        return run_id, int(epoch) if epoch else -1, f"棋譜学習・{progress}｜{run_date(run_id)}"
    if match := SELFPLAY_MODEL.fullmatch(path.stem):
        run_id, generation = match.groups()
        return f"selfplay_{run_id}", int(generation), f"自己対局学習・第{int(generation)}世代｜{run_date(run_id)}"
    if match := INITIAL_MODEL.fullmatch(path.stem):
        width, blocks, seed = match.groups()
        return path.name, 0, f"未学習モデル｜幅{width or 48}・{blocks or 2}ブロック・seed {seed}"
    if path.stem.startswith("01_"):
        return path.name, 0, "デモ棋譜で学習済み（動作確認用）"
    return path.name, 0, path.stem


# modelsフォルダ内のAIを学習回ごとに最新1件へまとめ、画面の選択肢リストと新旧引き継ぎ辞書を返す関数。
def model_choices(directory):
    latest = {}
    groups = {}
    for path in sorted(directory.glob("*.pt")):
        group, step, label = model_entry(path)
        groups[str(path)] = group
        if group not in latest or step > latest[group][0]:
            latest[group] = (step, str(path), label)
    replacements = {path: latest[group][1] for path, group in groups.items()}
    return [(path, label) for _, path, label in latest.values()], replacements
