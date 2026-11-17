# CPUを基準にGPUの出力差を調べ、GPU上で逆伝播まで実行します。
# これは計算経路の確認であり、棋力やGPUの速度を測るベンチマークではありません。

"""GPU/MPSで実際のモデルの順伝播・逆伝播を確認します。"""
import json
import cshogi
import torch
from src.ai.features import encode_board, legal_moves_and_labels
from src.ai.model import ShogiPolicy
from src.ai.train import choose_device


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    choose_device("mps")
    board = cshogi.Board()
    model = ShogiPolicy()
    x = torch.from_numpy(encode_board(board)).unsqueeze(0)
    with torch.no_grad():
        reference = model(x)
    model.to("mps")
    scores = model(x.to("mps"))
    maximum = float((scores.detach().cpu() - reference).abs().max())
    _, labels = legal_moves_and_labels(board)
    # ここでは合法手リスト内の0番目を仮の正解にし、GPUで損失と勾配を計算できるかだけを試します。
    loss = torch.nn.functional.cross_entropy(scores[:, labels], torch.tensor([0], device="mps"))
    loss.backward()
    torch.mps.synchronize()
    if maximum > .001 or not torch.isfinite(loss):
        raise ValueError("CPUとGPUの結果に想定以上の差があります。")
    print(json.dumps({"mps": True, "cpu_gpu_max_abs_difference": maximum, "loss": float(loss.detach().cpu()),
                      "parameters": sum(p.numel() for p in model.parameters()), "backward": "passed"}, indent=2))


if __name__ == "__main__":
    main()

