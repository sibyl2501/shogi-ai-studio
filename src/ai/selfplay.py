# 【読む順番 5/6】棋譜の正解ではなく、対局後の報酬を使って方策を更新します。
# REINFORCE：良い報酬を得た手の確率を上げ、悪い報酬を得た手の確率を下げる方策勾配法です。
# 1世代＝同じ重みで複数局を生成 → 全局の報酬から勾配を蓄積 → 1回だけ重みを更新。
# 価値ネットワーク、探索木、勝率予測を組み合わせた方式は実装していません。

"""自己対局の報酬で既存の方策モデルを更新する、小規模な方策勾配学習。

探索や価値ネットワークは使いません。各世代の全対局を更新前の方策で
生成し、温度もそろえたREINFORCE勾配を蓄積して一度だけ更新します。
途中停止時は未完了の世代を更新せず、完了世代のモデルを残します。
"""
import argparse
import json
import math
import signal
import time
from datetime import datetime
from pathlib import Path

import cshogi
import numpy as np
import torch
from torch import nn

from src.paths import STORAGE, atomic_json, prepare
from src.game.rules import outcome, declaring_win, export_kif
from .features import ACTION_SIZE, encode_board, legal_moves_and_labels
from .model import load_model, save_model
from .train import choose_device, emit

DEFAULT_CONFIG = {
    "generations": 3, "games": 8, "max_plies": 512, "batch_size": 16,
    "learning_rate": 0.0001, "temperature": 1.0, "discount": 0.995,
    "entropy_weight": 0.01, "material_reward": True,
    "device": "cpu", "seed": 42, "threads": 2,
}


# 既定値に利用者の設定を上書きし、計算前に範囲を確認します。
# Pythonではboolもintの仲間なので、Trueが対局数1と解釈されないよう別途除外します。
def validate_config(config):
    config = {**DEFAULT_CONFIG, **config}
    for key, low, high in (("generations", 1, 1000), ("games", 2, 100),
                           ("max_plies", 16, 2048), ("batch_size", 1, 64),
                           ("threads", 1, 4), ("seed", 0, 2**32 - 1)):
        value = config[key]
        if isinstance(value, bool) or int(value) != value or not low <= int(value) <= high:
            raise ValueError(f"{key}は{low}〜{high}の整数にしてください。")
        config[key] = int(value)
    if config["games"] % 2:
        raise ValueError("先後を揃えるため、1世代の対局数は偶数にしてください。")
    for key, low, high in (("learning_rate", 0.000001, 0.01), ("temperature", 0.1, 2.0),
                           ("discount", 0.9, 1.0), ("entropy_weight", 0.0, 0.1)):
        value = float(config[key])
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{key}は{low}〜{high}にしてください。")
        config[key] = value
    if config["device"] not in ("cpu", "mps"):
        raise ValueError("実行装置はcpuまたはmpsにしてください。")
    if not isinstance(config["material_reward"], bool):
        raise ValueError("駒の損得による補助報酬はtrueまたはfalseで指定してください。")
    return config


# 駒の価値を人が決めた単純な点数です。盤上の成駒と持ち駒を先手加算・後手減算します。
# 玉の安全や詰み筋は評価しません。この数値だけで実戦の優劣が決まるわけではありません。
def material_score(board):
    """先手から見た駒の損得。将棋の正式な勝敗や勝率ではありません。"""
    values = (0, 100, 300, 300, 400, 800, 1000, 500, 0,
              500, 500, 500, 500, 1000, 1200)
    score = sum((1 if piece < 16 else -1) * values[piece & 15]
                for piece in board.pieces if piece)
    hand_values = (100, 300, 300, 400, 500, 800, 1000)
    for color, hand in enumerate(board.pieces_in_hand):
        score += (1 if color == 0 else -1) * sum(n * v for n, v in zip(hand, hand_values))
    return score


# 勝敗は先手視点で+1/-1。手数上限の引き分けだけ、設定により駒の損得を補助に使います。
# tanhは値を-1〜1へなめらかに収め、さらに0.25倍して正式勝敗より弱い報酬にします。
# 千日手など他の引き分けに駒の損得の報酬は付けません。
def terminal_reward(board, result, use_material):
    """先手の報酬と由来を返します。手数上限の補助報酬は最大±0.25です。"""
    winner, reason = result
    if winner is not None:
        return (1.0 if winner == 0 else -1.0), "win_loss"
    if use_material and reason.startswith("手数上限"):
        return 0.25 * math.tanh(material_score(board) / 2000.0), "material_at_limit"
    return 0.0, "draw"


# 対局データを集める間は勾配を計算せず、合法手だけにsoftmaxをかけて抽選します。
# 抽選時の温度と、後で損失を計算する温度を一致させることが重要です。
# そうしないと「実際に手を選んだ確率」と「学習で仮定する確率」がずれます。
def sample_move(model, board, rng, temperature, device):
    moves, labels = legal_moves_and_labels(board)
    if not moves:
        raise ValueError("終局前の局面に合法手がありません。")
    if model is None:
        return moves[int(rng.integers(len(moves)))], None
    with torch.inference_mode():
        x = torch.from_numpy(encode_board(board)).unsqueeze(0).to(device)
        scores = model(x)[0, labels].cpu().numpy().astype(np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("モデルが正常な数値を出力しませんでした。")
    probabilities = np.exp((scores - scores.max()) / temperature)
    probabilities /= probabilities.sum()
    index = int(rng.choice(len(moves), p=probabilities))
    return moves[index], labels[index]


def play_game(model, opponent, config, rng, learner_color, stopping, progress):
    board = cshogi.Board()
    steps, moves = [], []
    while True:
        if stopping():
            return None
        result = outcome(board, config["max_plies"])
        if result is None and declaring_win(board):
            result = board.turn, "入玉宣言（27点法）"
        if result is not None:
            break
        # learner_color=Noneなら両者が同じ学習モデルを使い、両者の着手を保存します。
        # 固定モデルやランダムとの対局なら、学習側の手番だけを保存します。
        # 保存する局面はpush前です。push後の局面を正解の入力にすると対応が1手ずれます。
        learning_turn = learner_color is None or board.turn == learner_color
        player = model if learning_turn else opponent
        move, action = sample_move(player, board, rng, config["temperature"], config["device"])
        if not board.is_legal(move):
            raise ValueError("自己対局で不正な手を検出しました。")
        if learning_turn:
            steps.append({"sfen": board.sfen(), "action": action, "color": board.turn,
                          "ply": len(moves)})
        moves.append(cshogi.move_to_usi(move))
        board.push(move)
        if len(moves) % 16 == 0:
            progress(len(moves))
    reward, reward_kind = terminal_reward(board, result, config["material_reward"])
    # 同じ結果でも、後手の手には報酬の符号を反転して「その手を指した側の利得」にします。
    # discount^残り手数で、終局から遠い手への報酬を小さくします（discount=1なら減衰なし）。
    # 各手の良し悪しを個別に判定する仕組みではなく、終局の報酬をさかのぼって割り当てます。
    for step in steps:
        own_reward = reward if step["color"] == 0 else -reward
        step["reward"] = own_reward * config["discount"] ** (len(moves) - 1 - step["ply"])
    return {"moves": moves, "steps": steps, "winner": result[0], "reason": result[1],
            "plies": len(moves), "black_reward": reward, "reward_kind": reward_kind,
            "learner_color": learner_color}


# scores:(B,13689)、actions:(B,)、rewards:(B,)。log_softmaxでlog確率を安定に計算します。
# gatherは各行の「実際に選んだ手」の列だけを取り出します。[:,None]は(B,)→(B,1)。
# 損失の主項は-報酬×log(選んだ手の確率)。最小化すると正報酬の手の確率が上がります。
# entropy=-Σp log pは選択肢の散らばり。損失から引き、1種類の手へ早く偏りすぎるのを抑えます。
# ここでは全局面の和を返し、呼び出し側で世代内の対象局面数で割ります。
def reinforce_loss(scores, actions, rewards, temperature, entropy_weight):
    log_probs = torch.log_softmax(scores / temperature, dim=1)
    chosen = log_probs.gather(1, actions[:, None]).squeeze(1)
    entropy = -(log_probs.exp() * log_probs).sum(dim=1)
    return (-chosen * rewards - entropy_weight * entropy).sum()


def update_policy(model, optimizer, games, config, rng, stopping, progress):
    # 0報酬の引き分けには、勝敗を捏造して学習させません。
    steps = [step for game in games for step in game["steps"] if abs(step["reward"]) > 1e-12]
    result = {"positions": len(steps), "updated": False, "loss": None}
    if not steps or stopping():
        return result
    # 更新前の同じ方策から集めた局面を分割して計算します。optimizer.stepは最後に1回だけです。
    # バッチごとに重みを変えると、後のバッチは対局生成時と異なる方策で学ぶことになるためです。
    # 報酬0の局面は上で除外されるので、引き分け0報酬の手にはエントロピー項も適用しません。
    order = rng.permutation(len(steps))
    model.eval()  # 対局時と同じ方策。evalでも勾配は計算できます。
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    for offset in range(0, len(steps), config["batch_size"]):
        if stopping():
            optimizer.zero_grad(set_to_none=True)
            return result
        batch = [steps[int(index)] for index in order[offset:offset + config["batch_size"]]]
        xs, actions, rewards = [], [], []
        masks = np.zeros((len(batch), ACTION_SIZE), dtype=np.bool_)
        for index, step in enumerate(batch):
            board = cshogi.Board(step["sfen"])
            _, labels = legal_moves_and_labels(board)
            if step["action"] not in labels:
                raise ValueError("自己対局の学習ラベルが合法手ではありません。")
            xs.append(encode_board(board))
            actions.append(step["action"])
            rewards.append(step["reward"])
            masks[index, labels] = True
        device = config["device"]
        scores = model(torch.from_numpy(np.stack(xs)).to(device))
        scores = scores.masked_fill(~torch.from_numpy(masks).to(device), -1e9)
        loss = reinforce_loss(scores, torch.tensor(actions, device=device),
                              torch.tensor(rewards, dtype=torch.float32, device=device),
                              config["temperature"], config["entropy_weight"])
        if not torch.isfinite(loss):
            raise ValueError("自己対局学習の数値が不安定になりました。学習率を下げてください。")
        # 全体の局面数で割った勾配を各バッチから加算します。最後の端数バッチも同じ局面重みです。
        # ここで毎回zero_gradすると、それまでのバッチの勾配が消えてしまいます。
        (loss / len(steps)).backward()
        loss_sum += loss.item()
        progress(min(offset + len(batch), len(steps)), len(steps))
    if stopping():
        optimizer.zero_grad(set_to_none=True)
        return result
    # 停止要求があれば上で勾配を破棄し、世代の一部だけで更新しない設計です。
    # 全バッチが完了した場合だけ、蓄積した勾配を整えて1回更新します。
    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    result.update(updated=True, loss=loss_sum / len(steps))
    return result


def selfplay(config, from_model, opponent="self", stop_file=None, output_root=None):
    config = validate_config(config)
    prepare()
    root = Path(output_root) if output_root else STORAGE
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    record_dir = root / "records/selfplay" / run_id
    model_dir, report_dir = root / "models", root / "reports"
    for folder in (record_dir, model_dir, report_dir):
        folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config["threads"])
    torch.manual_seed(config["seed"])
    config["device"] = choose_device(config["device"])
    model, _ = load_model(from_model)
    model.to(config["device"])
    # 相手selfなら世代中の自分同士、randomなら学習しないランダム、パスなら固定モデルです。
    # 固定相手はoptimizerへ渡さないので更新されません。学習モデルだけが世代ごとに変わります。
    fixed = None
    if str(opponent) not in ("self", "random"):
        fixed, _ = load_model(opponent)
        fixed.to(config["device"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    started = time.monotonic()
    interrupted = {"stop": False}
    previous_sigterm = signal.signal(signal.SIGTERM, lambda *_: interrupted.update(stop=True))
    report_path = report_dir / f"selfplay_{run_id}.json"
    report = {"mode": "selfplay", "run_id": run_id, "from_model": str(from_model),
              "model_config": model.config, "parameters": sum(p.numel() for p in model.parameters()),
              "opponent": str(opponent), "config": config, "generations": [], "games": [],
              "latest_model": None, "stopped": False,
              "note": "方策勾配学習。勝敗報酬は±1、正式な引き分けは0。設定有効時のみ、手数上限の駒の損得を最大±0.25の補助報酬にします。棋力向上を保証するものではありません。"}

    def stopping():
        return interrupted["stop"] or bool(stop_file and Path(stop_file).exists())

    def save_report():
        report["elapsed_seconds"] = time.monotonic() - started
        atomic_json(report_path, report)

    emit("selfplay_started", run_id=run_id, config=config, model_config=model.config, records=str(record_dir),
         parameters=sum(p.numel() for p in model.parameters()))
    try:
        for generation in range(1, config["generations"] + 1):
            if stopping():
                break
            games = []
            rng = np.random.default_rng(config["seed"] + generation)
            for game_number in range(1, config["games"] + 1):
                learner_color = None if str(opponent) == "self" else (game_number - 1) % 2
                game = play_game(model, fixed, config, rng, learner_color, stopping,
                    lambda ply: emit("selfplay_progress", generation=generation,
                        generations=config["generations"], game=game_number,
                        games=config["games"], ply=ply))
                if game is None:
                    break
                stem = f"g{generation:04d}_{game_number:03d}"
                kif = record_dir / f"{stem}.kif"
                export_kif(kif, game["moves"], ("自己対局AI・先手", "自己対局AI・後手"),
                           (game["winner"], game["reason"]))
                atomic_json(record_dir / f"{stem}.json", game)
                brief = {k: v for k, v in game.items() if k not in ("moves", "steps")}
                brief.update(generation=generation, game=game_number, kif=str(kif))
                report["games"].append(brief)
                games.append(game)
                save_report()
                emit("selfplay_game", **brief)
            if stopping() or len(games) != config["games"]:
                break
            # 対局データをすべて集め終わってから更新に入ります。
            # KIFは人が読める棋譜、JSONは学習に使った局面・報酬も含む記録です。
            # 報酬がない世代は重みを更新せず、新しいモデルとしても保存しません。
            metrics = update_policy(model, optimizer, games, config, rng, stopping,
                lambda done, total: emit("selfplay_update", generation=generation,
                    generations=config["generations"], done=done, total=total))
            if stopping() and not metrics["updated"]:
                break
            generation_record = {"generation": generation, **metrics,
                "black_wins": sum(g["winner"] == 0 for g in games),
                "white_wins": sum(g["winner"] == 1 for g in games),
                "draws": sum(g["winner"] is None for g in games),
                "material_games": sum(g["reward_kind"] == "material_at_limit" for g in games),
                "model": None}
            if metrics["updated"]:
                path = model_dir / f"selfplay_{run_id}_g{generation:04d}.pt"
                metadata = {"kind": "selfplay", "run_id": run_id, "generation": generation,
                    "parent_model": report["latest_model"] or str(from_model),
                    "from_model": str(from_model), "opponent": str(opponent),
                    "config": config, "metrics": generation_record.copy(),
                    "label": f"自己対局学習・{generation}世代 / {config['games']}局ずつ",
                    "created": datetime.now().isoformat(timespec="seconds"),
                    "records": str(record_dir), "report": str(report_path)}
                save_model(path, model, metadata)
                generation_record["model"] = report["latest_model"] = str(path)
            report["generations"].append(generation_record)
            save_report()
            emit("selfplay_generation", **generation_record)
        report["stopped"] = stopping()
        save_report()
        emit("selfplay_finished", report=report, path=str(report_path))
        return report
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--from-model", required=True)
    parser.add_argument("--opponent", default="self")
    parser.add_argument("--stop-file")
    parser.add_argument("--output-root")
    args = parser.parse_args()
    try:
        selfplay(json.loads(Path(args.config).read_text(encoding="utf-8")),
                 args.from_model, args.opponent, args.stop_file, args.output_root)
    except Exception as exc:
        emit("error", message=str(exc))
        raise


if __name__ == "__main__":
    main()

