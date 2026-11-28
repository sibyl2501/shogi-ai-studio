"""【5/6】自己対局の勝敗報酬で方策モデルを更新するREINFORCE強化学習。

【REINFORCE（方策勾配法）の考え方】
1. AIに何局か対局させ、指した手をすべて記録します。
2. 勝った側が指した手には「+」、負けた側の手には「−」のご褒美（報酬）を付けます。
3. 「+」の手は次から選ばれやすく、「−」の手は選ばれにくくなるようにAIの重みを直します。
これを「世代」として繰り返します。お手本の棋譜が要らない代わりに、結果が偶然に左右されやすく、
多くの対局数が必要になる学習方法です（少ない局数では強くなる保証はありません）。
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
from src.game.rules import outcome, declaring_win, export_kif, material_score
from .features import ACTION_SIZE, encode_board, legal_moves_and_labels
from .model import load_model, save_model
from .train import choose_device, emit

# 自己対局学習の標準設定。
#   generations    … 「対局→更新」を何回繰り返すか
#   games          … 1世代で何局対局するか（先後を公平にするため偶数）
#   temperature    … 指し手のばらつき具合。大きいほどいろいろな手を試します
#   discount       … 終局から遠い手ほど報酬を少しずつ小さくする割合（0.995なら1手さかのぼるごとに0.5%減）
#   entropy_weight … 1つの手ばかり選ぶようにならないよう、選び方の多様さにも少し点を与える重み
#   material_reward… 手数上限で引き分けたとき、駒の損得を小さな報酬として使うかどうか
DEFAULT_CONFIG = {
    "generations": 3, "games": 8, "max_plies": 512, "batch_size": 16,
    "learning_rate": 0.0001, "temperature": 1.0, "discount": 0.995,
    "entropy_weight": 0.01, "material_reward": True,
    "device": "cpu", "seed": 42, "threads": 2,
}


# 自己対局の設定値（世代数・局数・温度・学習率など）が正しい範囲にあるかチェックして整える関数。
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


# 終局した盤面から先手視点のご褒美・反省点（勝ち+1、負け-1、手数上限時は駒損得で最大±0.25）を計算する関数。
def terminal_reward(board, result, use_material):
    winner, reason = result
    if winner is not None:
        return (1.0 if winner == 0 else -1.0), "win_loss"
    # tanh は値を -1〜+1 に収める関数。駒得が大きくても補助報酬は最大±0.25 に留め、本物の勝敗（±1）より小さくします。
    if use_material and reason.startswith("手数上限"):
        return 0.25 * math.tanh(material_score(board) / 2000.0), "material_at_limit"
    return 0.0, "draw"


# 対局中に合法手の中から温度付きの確率くじ引きで指し手を1つ選び、その手と通し番号を返す関数。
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
    # 温度付きソフトマックスで確率に直します（最大値を引くのは、exp の計算で数値があふれないようにするため）。
    probabilities = np.exp((scores - scores.max()) / temperature)
    probabilities /= probabilities.sum()
    index = int(rng.choice(len(moves), p=probabilities))
    return moves[index], labels[index]


# AI同士で1局を最初から終局まで指させ、各局面の記録と遡って割り当てた報酬をまとめて返す関数。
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
        # learner_color が None（同じモデル同士）なら両側の手を学習に使い、
        # 固定の相手と戦う場合は学習する側の手だけを記録します。
        learning_turn = learner_color is None or board.turn == learner_color
        player = model if learning_turn else opponent
        move, action = sample_move(player, board, rng, config["temperature"], config["device"])
        if not board.is_legal(move):
            raise ValueError("自己対局で不正な手を検出しました。")
        if learning_turn:
            steps.append({"sfen": board.sfen(), "action": action, "color": board.turn, "ply": len(moves)})
        moves.append(cshogi.move_to_usi(move))
        board.push(move)
        if len(moves) % 16 == 0:
            progress(len(moves))
    reward, reward_kind = terminal_reward(board, result, config["material_reward"])
    # reward は先手から見た値なので、後手の手には符号を反転して「その手を指した側から見た報酬」にします。
    # さらに discount の (残り手数) 乗を掛け、終局に近い手ほど結果への影響が大きいとみなします。
    for step in steps:
        own_reward = reward if step["color"] == 0 else -reward
        step["reward"] = own_reward * config["discount"] ** (len(moves) - 1 - step["ply"])
    return {"moves": moves, "steps": steps, "winner": result[0], "reason": result[1],
            "plies": len(moves), "black_reward": reward, "reward_kind": reward_kind,
            "learner_color": learner_color}


# 勝った時の手を選びやすく・負けた手を選びにくくし、1つの手に偏りすぎないよう調整する損失値を計算する関数。
def reinforce_loss(scores, actions, rewards, temperature, entropy_weight, legal=None):
    # log_probs：各手を選ぶ確率の対数。chosen は実際に指した手の分だけを取り出したものです。
    log_probs = torch.log_softmax(scores / temperature, dim=1)
    chosen = log_probs.gather(1, actions[:, None]).squeeze(1)
    terms = log_probs.exp() * log_probs
    if legal is not None:
        terms = torch.where(legal, terms, torch.zeros_like(terms))
    # エントロピー：確率がいろいろな手に散らばっているほど大きくなる値（選び方の多様さ）。
    entropy = -terms.sum(dim=1)
    # 「報酬 × その手の確率の対数」を大きくしたいので、符号を反転して最小化する損失にします。
    # 報酬が＋ならその手の確率が上がる方向へ、−なら下がる方向へ重みが直されます。
    return (-chosen * rewards - entropy_weight * entropy).sum()


# 1世代で集めた全対局の報酬付き局面から変化量をためて、最後に1回だけAIの重みを更新する関数。
def update_policy(model, optimizer, games, config, rng, stopping, progress):
    # 報酬が0（引き分け）の局面は重みを動かさないので、計算を省くため最初に除きます。
    steps = [step for game in games for step in game["steps"] if abs(step["reward"]) > 1e-12]
    result = {"positions": len(steps), "updated": False, "loss": None}
    if not steps or stopping():
        return result
    order = rng.permutation(len(steps))
    model.eval()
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
        legal = torch.from_numpy(masks).to(device)
        scores = model(torch.from_numpy(np.stack(xs)).to(device)).masked_fill(~legal, -1e9)
        loss = reinforce_loss(scores, torch.tensor(actions, device=device),
                              torch.tensor(rewards, dtype=torch.float32, device=device),
                              config["temperature"], config["entropy_weight"], legal=legal)
        if not torch.isfinite(loss):
            raise ValueError("自己対局学習の数値が不安定になりました。学習率を下げてください。")
        # 全局面の平均になるよう len(steps) で割ってから修正量をためていきます（重みの更新はまだしません）。
        (loss / len(steps)).backward()
        loss_sum += loss.item()
        progress(min(offset + len(batch), len(steps)), len(steps))
    if stopping():
        optimizer.zero_grad(set_to_none=True)
        return result
    # ためた修正量で、この世代につき1回だけ重みを直します。
    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    result.update(updated=True, loss=loss_sum / len(steps))
    return result


# 「対局を集める → AIを更新する → 世代モデルと棋譜を保存する」を指定世代数だけ繰り返す自己対局の本体関数。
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

    # 停止ボタンや終了合図が届いているかを確認する内部関数。
    def stopping():
        return interrupted["stop"] or bool(stop_file and Path(stop_file).exists())

    # ここまでの自己対局の勝敗や経過時間をレポートJSONへ保存する内部関数。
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
            # 世代ごとに種を変えた乱数を使い、毎世代違う対局になるようにします（同じ設定なら再現も可能）。
            rng = np.random.default_rng(config["seed"] + generation)
            for game_number in range(1, config["games"] + 1):
                # 固定の相手と戦う場合は、1局ごとに学習側の先手・後手を入れ替えて公平にします。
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
            # 1世代分の対局がそろわないまま停止した場合は、偏ったデータで更新しないよう、その世代の更新を行いません。
            if stopping() or len(games) != config["games"]:
                break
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
                for old in model_dir.glob(f"selfplay_{run_id}_g*.pt"):
                    if old != path:
                        old.unlink(missing_ok=True)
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


# コマンドライン引数から開始モデルや対戦相手を受け取り、自己対局学習を開始する入口の関数。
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
