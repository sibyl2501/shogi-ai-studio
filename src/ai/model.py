"""小さなCNNで、各指し手の選びやすさ（logit）を出力します。

最後の出力は勝率ではありません。合法手だけに絞って次の一手を選びます。
"""
import torch
from torch import nn
from .features import CHANNELS, ACTION_PLANES, FORMAT_VERSION

DEFAULT_CONFIG = {"width": 48, "blocks": 2}


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
        )

    def forward(self, x):
        return torch.relu(x + self.body(x))


class ShogiPolicy(nn.Module):
    def __init__(self, width=48, blocks=2):
        super().__init__()
        if width < 8 or width % 8 or not 1 <= blocks <= 8:
            raise ValueError("widthは8の倍数、blocksは1〜8にしてください。")
        self.config = {"width": width, "blocks": blocks}
        self.stem = nn.Sequential(nn.Conv2d(CHANNELS, width, 3, padding=1, bias=False), nn.GroupNorm(8, width), nn.ReLU())
        self.body = nn.Sequential(*(ResidualBlock(width) for _ in range(blocks)))
        self.policy_head = nn.Conv2d(width, ACTION_PLANES, 1)

    def forward(self, x):
        return self.policy_head(self.body(self.stem(x))).flatten(1)


def save_model(path, model, metadata):
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"format_version": FORMAT_VERSION, "config": model.config,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "metadata": metadata}, temporary)
    temporary.replace(path)


def load_model(path):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle.get("format_version") != FORMAT_VERSION:
        raise ValueError("モデルの形式がこのアプリと一致しません。")
    model = ShogiPolicy(**bundle["config"])
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    return model, bundle.get("metadata", {})
