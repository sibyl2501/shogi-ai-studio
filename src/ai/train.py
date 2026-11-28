"""【4/6】棋譜の次の一手を学ぶ教師あり学習。画面からもCLI（`python -m src.ai.train`）からも同じ処理を実行します。"""
import argparse
import json
import signal
import sqlite3
import time
from datetime import datetime
from pathlib import Path
import cshogi
import numpy as np
import torch
from torch import nn
from src.paths import DB, MODELS, CHECKPOINTS, REPORTS, prepare, atomic_json
from src.game.dataset import fingerprint, summary
from .features import encode_board, legal_moves_and_labels, ACTION_SIZE, FORMAT_VERSION
from .model import ShogiPolicy, load_model, save_model


# 学習の進み具合や結果を1行のJSON文字にして、親プロセス（画面側）へリアルタイムに知らせる関数。
def emit(event, **values):
    print(json.dumps({"event": event, **values}, ensure_ascii=False), flush=True)


# 学習やテストに使う局面を、データベースから少しずつ取り出して数値データに変換するクラス。
class PositionStore:
    # 指定された区分（train / validation / test）の局面ID一覧だけをメモリへ読み込む初期化処理。
    def __init__(self, db, split):
        self.conn = sqlite3.connect(db, timeout=30)
        self.ids = [row[0] for row in self.conn.execute(
            "SELECT p.id FROM positions p JOIN games g ON g.id=p.game_id WHERE g.split=? ORDER BY p.id", (split,))]

    # この区分に含まれている全局面数を返す関数。
    def __len__(self):
        return len(self.ids)

    # 指定された複数局面のデータをまとめてDBから取り出し、盤面配列・正解手・合法手マスクに変換して返す関数。
    def batch(self, indices, device):
        target_ids = [self.ids[int(index)] for index in indices]
        placeholders = ",".join("?" for _ in target_ids)
        rows = {
            row_id: (sfen, action)
            for row_id, sfen, action in self.conn.execute(
                f"SELECT id,sfen,action FROM positions WHERE id IN ({placeholders})", target_ids
            )
        }
        xs, ys = [], []
        masks = np.zeros((len(target_ids), ACTION_SIZE), dtype=np.bool_)
        for batch_index, row_id in enumerate(target_ids):
            sfen, action = rows[row_id]
            board = cshogi.Board(sfen)
            xs.append(encode_board(board))
            ys.append(action)
            _, labels = legal_moves_and_labels(board)
            masks[batch_index, labels] = True
            if not masks[batch_index, action]:
                raise ValueError("学習ラベルが合法手に含まれません。棋譜を確認してください。")
        return (torch.from_numpy(np.stack(xs)).to(device),
                torch.tensor(ys, dtype=torch.long, device=device),
                torch.from_numpy(masks).to(device))

    # 使い終わったデータベース接続を閉じる関数。
    def close(self):
        self.conn.close()


# AIの重みを変えずに未知の棋譜を解かせ、誤差や「1位・上位3位にお手本の手が入った割合」を採点する関数。
def evaluate(model, store, batch_size=16, device="cpu", stop=None):
    if not len(store):
        return None
    model.eval()
    loss_sum = correct1 = correct3 = count = 0
    with torch.inference_mode():
        for offset in range(0, len(store), batch_size):
            if stop and stop():
                return None
            x, target, legal = store.batch(range(offset, min(offset + batch_size, len(store))), device)
            scores = model(x).masked_fill(~legal, -1e9)
            loss_sum += nn.functional.cross_entropy(scores, target, reduction="sum").item()
            top = scores.topk(3, dim=1).indices
            correct1 += (top[:, 0] == target).sum().item()
            correct3 += (top == target[:, None]).any(dim=1).sum().item()
            count += len(target)
    return {"loss": loss_sum / count, "top1": correct1 / count, "top3": correct3 / count, "positions": count}


# CPUとMacのGPU（MPS）のどちらで計算するかを決め、GPU選択時は実際に計算が通るか事前テストする関数。
def choose_device(requested):
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("この環境ではMPSを利用できません。CPUを選んでください。")
        layer = nn.Conv2d(1, 1, 3, padding=1).to("mps")
        layer(torch.ones(1, 1, 9, 9, device="mps")).sum().backward()
        torch.mps.synchronize()
        return "mps"
    return "cpu"


# お手本棋譜とAIの予想のズレを少しずつ減らすようにAIを反復学習させ、最新のモデルとしおりを保存する本体関数。
def train(config, db=DB, resume=None, from_model=None, stop_file=None, output_root=None):
    prepare()
    root = Path(output_root) if output_root else None
    model_dir, checkpoint_dir, report_dir = ((root / "models", root / "checkpoints", root / "reports") if root else (MODELS, CHECKPOINTS, REPORTS))
    for folder in (model_dir, checkpoint_dir, report_dir):
        folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, min(int(config.get("threads", 2)), 4)))
    torch.manual_seed(int(config["seed"]))
    device = choose_device(config.get("device", "cpu"))
    data_hash = fingerprint(db)
    data_summary = summary(db)
    training = PositionStore(db, "train")
    validation = PositionStore(db, "validation")
    if not len(training):
        raise ValueError("学習用の局面がありません。先にKIF棋譜を読み込んでください。")
    if not 1 <= int(config["epochs"]) <= 10000 or not 1 <= int(config["batch_size"]) <= 256:
        raise ValueError("学習回数またはバッチサイズが範囲外です。")
    if not 0 < float(config["learning_rate"]) <= 0.1:
        raise ValueError("学習率は0より大きく、0.1以下にしてください。")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    epoch = cursor = 0
    history = []
    epoch_loss = epoch_count = 0
    resumed = None
    if resume:
        resumed = torch.load(resume, map_location="cpu", weights_only=True)
        if resumed.get("format_version") != FORMAT_VERSION or resumed["data_hash"] != data_hash:
            raise ValueError("再開データと現在の棋譜が一致しません。追加した棋譜で学ぶ場合は、保存モデルから追加学習してください。")
        old_config = resumed["config"]
        config = {**old_config, "epochs": config["epochs"], "device": device}
        model = ShogiPolicy(**resumed["model_config"])
        model.load_state_dict(resumed["state_dict"])
        run_id, epoch, cursor = resumed["run_id"], resumed["epoch"], resumed["cursor"]
        history = resumed["history"]
        epoch_loss, epoch_count = resumed.get("epoch_loss", 0.0), resumed.get("epoch_count", 0)
        if int(config["epochs"]) <= epoch:
            raise ValueError(f"すでに{epoch}回完了しています。学習回数を{epoch + 1}以上にしてください。")
    elif from_model:
        model, _ = load_model(from_model)
    else:
        model = ShogiPolicy(width=int(config["width"]), blocks=int(config["blocks"]))
    config = {**config, **model.config}
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config.get("weight_decay", 0.0001)))
    if resumed:
        optimizer.load_state_dict(resumed["optimizer"])
        torch.set_rng_state(resumed["rng"])
    start_time = time.monotonic()
    prior_seconds = resumed.get("elapsed_seconds", 0.0) if resumed else 0.0
    checkpoint_path = checkpoint_dir / f"{run_id}.latest.pt"
    interrupted = {"stop": False}
    previous_sigterm = signal.signal(signal.SIGTERM, lambda *_: interrupted.update(stop=True))

    # 画面からの「停止して保存」合図や終了要求が届いているかを確認する内部関数。
    def stopping():
        return interrupted["stop"] or bool(stop_file and Path(stop_file).exists())

    # 次回まったく同じ続きから学習を再開できるよう、途中の状態を「しおり（.latest.pt）」として1件保存する内部関数。
    def save_checkpoint():
        state = {"format_version": FORMAT_VERSION, "run_id": run_id, "config": config,
                 "model_config": model.config, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                 "optimizer": optimizer.state_dict(), "epoch": epoch, "cursor": cursor,
                 "epoch_loss": epoch_loss, "epoch_count": epoch_count, "history": history,
                 "data_hash": data_hash, "rng": torch.get_rng_state(),
                 "elapsed_seconds": prior_seconds + time.monotonic() - start_time}
        temporary = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
        torch.save(state, temporary)
        temporary.replace(checkpoint_path)
        for old in checkpoint_dir.glob("*.latest.pt"):
            if old != checkpoint_path:
                old.unlink(missing_ok=True)

    emit("started", run_id=run_id, device=device, model_config=model.config, parameters=sum(p.numel() for p in model.parameters()),
         data=data_summary, epochs=config["epochs"], checkpoint=str(checkpoint_path), history=history)
    stopped = False
    try:
        while epoch < int(config["epochs"]):
            generator = torch.Generator().manual_seed(int(config["seed"]) + epoch)
            order = torch.randperm(len(training), generator=generator).tolist()
            model.train()
            while cursor < len(order):
                if stopping():
                    stopped = True
                    break
                indices = order[cursor:cursor + int(config["batch_size"])]
                x, target, legal = training.batch(indices, device)
                optimizer.zero_grad(set_to_none=True)
                scores = model(x).masked_fill(~legal, -1e9)
                loss = nn.functional.cross_entropy(scores, target)
                if not torch.isfinite(loss):
                    raise ValueError("学習の数値が不安定になりました。学習率を下げてください。")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                cursor += len(indices)
                epoch_loss += loss.item() * len(indices)
                epoch_count += len(indices)
                emit("progress", epoch=epoch + 1, epochs=config["epochs"], done=cursor, total=len(order),
                     loss=epoch_loss / epoch_count, elapsed_seconds=prior_seconds + time.monotonic() - start_time)
            if stopped:
                break
            val = evaluate(model, validation, int(config["batch_size"]), device, stopping)
            if stopping():
                stopped = True
                break
            epoch += 1
            record = {"epoch": epoch, "train_loss": epoch_loss / epoch_count, "validation": val}
            history.append(record)
            cursor = 0
            epoch_loss = epoch_count = 0
            model_path = model_dir / f"{run_id}_e{epoch:04d}.pt"
            metadata = {"kind": "trained", "run_id": run_id, "epoch": epoch, "data_hash": data_hash,
                        "data": data_summary, "metrics": record, "config": config,
                        "label": f"学習済み・{epoch}回 / {data_summary['games']}局", "created": datetime.now().isoformat(timespec="seconds")}
            save_model(model_path, model, metadata)
            for old in model_dir.glob(f"{run_id}_*.pt"):
                if old != model_path:
                    old.unlink(missing_ok=True)
            save_checkpoint()
            atomic_json(report_dir / f"training_{run_id}.json", {"run_id": run_id, "config": config, "data": data_summary, "data_hash": data_hash, "history": history})
            emit("epoch", **record, model=str(model_path))
        if stopped:
            save_checkpoint()
            if epoch == 0:
                partial = model_dir / f"{run_id}_paused.pt"
                save_model(partial, model, {"kind": "partial", "epoch": epoch, "data_hash": data_hash,
                           "label": f"学習途中・{epoch}回完了＋{cursor}局面", "data": data_summary})
        emit("finished", stopped=stopped, checkpoint=str(checkpoint_path), history=history,
             elapsed_seconds=prior_seconds + time.monotonic() - start_time)
        return history
    finally:
        training.close()
        validation.close()
        signal.signal(signal.SIGTERM, previous_sigterm)


# コマンドライン引数から設定ファイルや再開先を受け取り、学習処理を開始する入口の関数。
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--db", default=str(DB))
    parser.add_argument("--resume")
    parser.add_argument("--from-model")
    parser.add_argument("--stop-file")
    parser.add_argument("--output-root")
    args = parser.parse_args()
    try:
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        train(config, args.db, args.resume, args.from_model, args.stop_file, args.output_root)
    except Exception as exc:
        emit("error", message=str(exc))
        raise


if __name__ == "__main__":
    main()
