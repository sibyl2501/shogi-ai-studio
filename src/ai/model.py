"""【2/6】方策専用の小さな残差CNN（ShogiPolicy）と、モデルファイルの保存・読込・一覧集約。

【AIの形（ざっくり）】
  盤面(42枚の9×9シート) → stem(入口の畳み込み) → 残差ブロック×blocks → policy_head → 13,689個の点数
- 畳み込み（Conv2d 3×3）：あるマスの周囲3×3マスを見て特徴を作る処理です。層を重ねるほど広い範囲が見えます。
- width（幅）：各層で何種類の特徴を同時に扱うか。大きいほど賢くなりうるが、計算が重くなります。
- blocks（ブロック数）：残差ブロックを何段重ねるか。
- このAIは「次の一手の候補に点数を付ける」だけで、勝率の予測や先読みはしません（方策ネットワーク）。
"""
import re
import torch
from torch import nn
from .features import CHANNELS, ACTION_PLANES, FORMAT_VERSION

# モデルファイル名から「どの学習の・何回目か」を読み取るための正規表現（文字列の型）です。
RUN_ID = r"\d{8}_\d{6}_\d{6}"                                         # 例：20261118_203042_123456（日付_時刻_マイクロ秒）
TRAINING_MODEL = re.compile(rf"({RUN_ID})_(?:e(\d+)|paused)")          # 例：..._e0010.pt（10回目）/ ..._paused.pt（中断）
SELFPLAY_MODEL = re.compile(rf"selfplay_({RUN_ID})_g(\d+)")            # 例：selfplay_..._g0003.pt（第3世代）
INITIAL_MODEL = re.compile(r"00_未学習_(?:w(\d+)_b(\d+)_)?seed(\d+)")  # 例：00_未学習_w96_b2_seed42.pt


# 周囲3×3マスの駒のつながりを読み取り、元の情報に足し合わせるAI内部の1ブロック部品。
class ResidualBlock(nn.Module):
    # 畳み込み層と正規化層（GroupNorm）を2段重ねたブロックを組み立てる初期化処理。
    def __init__(self, width):
        super().__init__()
        # GroupNorm(8, width)：特徴を8グループに分けて数値の大きさをそろえ、学習を安定させます。
        # （よく使われる BatchNorm と違い、1局面ずつ推論しても学習時と同じ動きになるので、対局用に向いています。）
        # bias=False：直後の正規化で打ち消されるため、畳み込み側の足し算（バイアス）は省いています。
        self.body = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
        )

    # 入力された特徴に入力変化分を足し、負の値を0に整えて次の層へ渡す計算処理。
    def forward(self, x):
        # 「x + 変化分」とするのが残差（ResNet）の工夫です。元の情報が消えにくく、深くしても学習しやすくなります。
        return torch.relu(x + self.body(x))


# 盤面の数字シートを受け取り、全13,689通りの指し手に「どれくらい指したいか（点数）」をつけるAI本体。
class ShogiPolicy(nn.Module):
    # 指定された幅（width）とブロック数（blocks）に合わせてAIの神経回路を組み立てる初期化処理。
    def __init__(self, width=48, blocks=2):
        super().__init__()
        # GroupNorm を8グループに分けるため、width は8で割り切れる必要があります。
        if width < 8 or width % 8 or not 1 <= blocks <= 8:
            raise ValueError("widthは8の倍数、blocksは1〜8にしてください。")
        self.config = {"width": width, "blocks": blocks}
        self.stem = nn.Sequential(nn.Conv2d(CHANNELS, width, 3, padding=1, bias=False), nn.GroupNorm(8, width), nn.ReLU())
        self.body = nn.Sequential(*(ResidualBlock(width) for _ in range(blocks)))
        # 1×1畳み込みで、各マス（＝移動先）ごとに169種類（＝移動元・成り・打ち）の点数を出します。
        # 169 × 81マス = 13,689 通りで、features.move_label の番号の付け方と対応しています。
        self.policy_head = nn.Conv2d(width, ACTION_PLANES, 1)

    # 盤面データ(B,42,9,9)から全候補手の点数(B,13689)を計算して出力する処理。
    def forward(self, x):
        # flatten(1)：(B,169,9,9) を (B,13689) の1列に並べ直します。番号 = 種類×81 + 移動先マス になります。
        return self.policy_head(self.body(self.stem(x))).flatten(1)


# AIの重みデータと構造・説明メモをセットにして、壊れないよう仮ファイル経由で .pt ファイルへ保存する関数。
def save_model(path, model, metadata):
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    # 重みは CPU 側に移してから保存します（GPU/MPS で学習した場合でも、どの環境でも読めるようにするため）。
    torch.save({"format_version": FORMAT_VERSION, "config": model.config,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "metadata": metadata}, temporary)
    # 書き終わってから名前を入れ替えるので、保存中に止まっても元のファイルは壊れません。
    temporary.replace(path)


# 保存済みの .pt ファイルからAIの構造と重みを復元し、すぐ推論できる状態にして返す関数。
def load_model(path):
    # weights_only=True：数値データ以外（プログラム）を読み込まない安全な読み方です。
    # 他人からもらった .pt ファイルに悪意のあるコードが入っていても実行されません。
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle.get("format_version") != FORMAT_VERSION:
        raise ValueError("モデルの形式がこのアプリと一致しません。")
    model = ShogiPolicy(**bundle["config"])
    model.load_state_dict(bundle["state_dict"])
    model.eval()  # 推論（対局）用のモードに切り替えます。
    return model, bundle.get("metadata", {})


# ファイル名に含まれる実行ID（20261118_203042_...）を「2026/11/18 20:30:42」の日時表示に整える関数。
def run_date(run_id):
    date, time, _ = run_id.split("_")
    return f"{date[:4]}/{date[4:6]}/{date[6:]} {time[:2]}:{time[2:4]}:{time[4:]}"


# モデルファイルを開かずに、ファイル名だけから「どの学習か・何回進んだか・画面に出す名前」を判定する関数。
# 戻り値は (まとめる単位, 進み具合, 表示名)。進み具合が大きいものほど新しいモデルとして扱います。
def model_entry(path):
    if match := TRAINING_MODEL.fullmatch(path.stem):
        run_id, epoch = match.groups()
        progress = f"{int(epoch)}回" if epoch else "中断時点"
        # 中断モデルは -1 にして、同じ学習で1回でも完了したモデルがあればそちらを優先させます。
        return run_id, int(epoch) if epoch else -1, f"棋譜学習・{progress}｜{run_date(run_id)}"
    if match := SELFPLAY_MODEL.fullmatch(path.stem):
        run_id, generation = match.groups()
        return f"selfplay_{run_id}", int(generation), f"自己対局学習・第{int(generation)}世代｜{run_date(run_id)}"
    if match := INITIAL_MODEL.fullmatch(path.stem):
        width, blocks, seed = match.groups()
        # 古いファイル名「00_未学習_seed42.pt」には幅・ブロック数が書かれていないため、当時の標準値（48・2）を表示します。
        return path.name, 0, f"未学習モデル｜幅{width or 48}・{blocks or 2}ブロック・seed {seed}"
    if path.stem.startswith("01_"):
        return path.name, 0, "デモ棋譜で学習済み（動作確認用）"
    return path.name, 0, path.stem


# modelsフォルダ内のAIを学習回ごとに最新1件へまとめ、画面の選択肢リストと新旧引き継ぎ辞書を返す関数。
def model_choices(directory):
    latest = {}  # まとめる単位 → (進み具合, パス, 表示名) のうち最も新しいもの
    groups = {}  # 各ファイルのパス → まとめる単位
    for path in sorted(directory.glob("*.pt")):
        group, step, label = model_entry(path)
        groups[str(path)] = group
        if group not in latest or step > latest[group][0]:
            latest[group] = (step, str(path), label)
    # 「古いファイル → 同じ学習の最新ファイル」の対応表。画面で古いモデルを選んでいた場合に、最新へ自動で切り替えるために使います。
    replacements = {path: latest[group][1] for path, group in groups.items()}
    return [(path, label) for _, path, label in latest.values()], replacements
