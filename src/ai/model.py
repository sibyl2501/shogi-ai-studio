# 【読む順番 2/6】数値化した盤面を受け取り、全候補手の点数を出すCNNです。
# CNN（畳み込みニューラルネットワーク）は、近くのマスの配置を共通の重みで調べます。
# 学習するパラメータは主にConv2dの重み・バイアスとGroupNormの調整係数です。
# モデルは一手の傾向を出します。ここには先の局面を探索する処理はありません。

"""小さなCNNで、各指し手の選びやすさ（logit）を出力します。

最後の出力は勝率ではありません。合法手だけに絞って次の一手を選びます。
"""
import torch
from torch import nn
from .features import CHANNELS, ACTION_PLANES, FORMAT_VERSION

DEFAULT_CONFIG = {"width": 48, "blocks": 2}


# 残差ブロック：入力xへ、学習した変化body(x)を足して出力します。
# 深い層を通っても元の情報と勾配が伝わりやすくなる設計です。
# nn.Moduleを継承すると、内部の層のパラメータをPyTorchが追跡できます。
class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        # Sequentialは層を上から順に適用します。3×3畳み込みは周辺9マスの値を混ぜます。
        # padding=1は外側に0を足し、9×9の縦横サイズを維持します。
        # GroupNormは特徴を8グループに分けて正規化し、小さなバッチでも使えます。
        # ReLUは負の値を0にする非線形処理です。非線形があることで単なる線形変換以上を表現します。
        self.body = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
        )

    def forward(self, x):
        # xとbody(x)は同じ形(B,width,9,9)なので要素ごとに加算できます。
        # Bはバッチサイズ、つまり一度に計算する局面数です。
        return torch.relu(x + self.body(x))


# Policy（方策）とは局面から手の選び方を決める仕組みです。
# widthは内部の特徴の層数、blocksは残差ブロック数。大きくすると表現力と計算量が増えます。
# widthを8の倍数にするのはGroupNorm(8,width)で等分するためです。
class ShogiPolicy(nn.Module):
    def __init__(self, width=48, blocks=2):
        super().__init__()
        if width < 8 or width % 8 or not 1 <= blocks <= 8:
            raise ValueError("widthは8の倍数、blocksは1〜8にしてください。")
        self.config = {"width": width, "blocks": blocks}
        # 入力(B,42,9,9) → stemで(B,width,9,9) → bodyでも同じ形を保ちます。
        # *(... for ...)は、指定個数のResidualBlockをSequentialの引数へ展開するPythonの書き方です。
        # policy_headの1×1畳み込みは各マスのwidth個の特徴を169個の手の点数へ変換します。
        self.stem = nn.Sequential(nn.Conv2d(CHANNELS, width, 3, padding=1, bias=False), nn.GroupNorm(8, width), nn.ReLU())
        self.body = nn.Sequential(*(ResidualBlock(width) for _ in range(blocks)))
        self.policy_head = nn.Conv2d(width, ACTION_PLANES, 1)

    def forward(self, x):
        # 出力(B,169,9,9)の先頭のB軸を残し、flatten(1)で(B,13689)にします。
        # この並びがfeatures.move_labelのplane×81+移動先という約束に一致します。
        # 出力はlogit（確率にする前の点数）です。学習時は交差エントロピー、対局時は合法手選択に渡します。
        return self.policy_head(self.body(self.stem(x))).flatten(1)


# state_dictは「層の名前→重み等のテンソル」の辞書です。
# detach()で勾配計算とのつながりを外し、cpu()でGPUに依存しない保存内容にします。
# 構造configと形式バージョンも一緒に保存し、読み込む側が同じモデルを再構築できます。
# 一時ファイルを書いてから置換することで、書き込み途中のモデルが本番名になるのを避けます。
def save_model(path, model, metadata):
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"format_version": FORMAT_VERSION, "config": model.config,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "metadata": metadata}, temporary)
    temporary.replace(path)


# まずCPU上に読み込み、構造を作ってから重みを復元します。
# weights_only=Trueは読み込めるオブジェクトを制限するPyTorchの読み込みモードです。
# eval()は推論用の層の動作設定です。勾配を無効にするinference_mode()とは役割が違います。
def load_model(path):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle.get("format_version") != FORMAT_VERSION:
        raise ValueError("モデルの形式がこのアプリと一致しません。")
    model = ShogiPolicy(**bundle["config"])
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    return model, bundle.get("metadata", {})

