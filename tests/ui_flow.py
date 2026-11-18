"""ユーザーの保存先を使わず、画面→学習→比較までを実行する検証。"""
import os
import json
import time
import faulthandler
from pathlib import Path
import cshogi
from PySide6.QtCore import Qt, QPoint, QProcess
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from src.paths import ROOT, STORAGE, MODELS
from src.main import ensure_initial_model
from src.game.dataset import summary
from scripts.create_samples import create_samples
from src.ui.window import MainWindow


def wait_until(predicate, timeout=30):
    start = time.monotonic()
    while not predicate():
        QTest.qWait(10)
        time.sleep(.01)  # Qtの待機中もPythonワーカースレッドを進めます。
        if time.monotonic() - start > timeout:
            raise TimeoutError("画面検証の時間上限です。")


def main():
    faulthandler.dump_traceback_later(15, repeat=False)
    if STORAGE == ROOT:
        raise RuntimeError("SHOGI_AI_DATA_HOMEに検証専用フォルダを指定してください。")
    from src.paths import prepare
    prepare()
    initial_path = ensure_initial_model()
    from src.ai.model import load_model
    initial_model, _ = load_model(initial_path)
    expected_width = initial_model.config["width"]
    expected_count = sum(p.numel() for p in initial_model.parameters())
    files = create_samples()
    app = QApplication([])
    window = MainWindow()
    assert f"幅{expected_width}" in window.self_model_info.text(), window.self_model_info.text()
    assert f"{expected_count:,}" in window.self_model_info.text(), window.self_model_info.text()
    window.show()
    QTest.qWait(100)
    outputs = Path(os.environ["SHOGI_AI_QA_OUTPUT"])
    outputs.mkdir(parents=True, exist_ok=True)
    board = window.board_widget
    # 両者の持ち駒が0種類から7種類になっても、描画領域とマスの座標は同じです。
    original_size = window.size()
    window.resize(window.minimumSize())
    QTest.qWait(10)
    original_geometry = (board.geometry(), board.geometry_values())
    window.board = cshogi.Board("4k4/9/9/9/9/9/9/9/4K4 b 10P2L2N2S2G2B2R8p2l2n2s2g2b2r 1")
    window.update_game()
    QTest.qWait(10)
    assert original_geometry == (board.geometry(), board.geometry_values())
    assert window.my_hands[0].text() == "歩 10"
    assert not window.opponent_hands[0].isEnabled()
    window.my_hands[0].click()
    assert window.my_hands[0].isChecked() and board.destinations
    window.start_game()
    assert not window.my_hands[0].isEnabled()
    window.resize(original_size)
    QTest.qWait(10)
    # 実際の盤面上をクリックして歩を動かし、AIの応手まで待ちます。
    left, top, cell = board.geometry_values()
    for column, row in ((2, 6), (2, 5)):
        QTest.mouseClick(board, Qt.LeftButton, Qt.NoModifier, QPoint(int(left + (column + .5) * cell), int(top + (row + .5) * cell)))
    wait_until(lambda: len(window.moves) == 2 and not window.thinking)
    assert window.moves[0] == "7g7f", window.moves
    window.grab().save(str(outputs / "対局画面.png"))
    # 学習画面から棋譜を取り込み、3回学習します。
    window.tabs.setCurrentIndex(1)
    window.import_records(files)
    wait_until(lambda: not window.workers)
    assert summary()["games"] == 12
    window.epochs.setValue(3)
    window.start_training()
    wait_until(lambda: window.process.state() == QProcess.NotRunning, 60)
    assert not window.job_error, window.stderr_text
    assert len(window.chart.history) == 3
    assert window.chart.history[-1]["train_loss"] < window.chart.history[0]["train_loss"]
    QTest.qWait(100)
    window.grab().save(str(outputs / "学習画面.png"))
    trained = sorted(MODELS.glob("*_e0003.pt"))[-1]
    earlier = sorted(MODELS.glob("*_e0001.pt"))[-1]
    for combo in (window.game_model, window.compare_a, window.train_source):
        assert combo.findData(str(earlier)) == -1
        assert combo.itemText(combo.findData(str(trained))).startswith("棋譜学習・3回｜")
    window.compare_a.setCurrentIndex(window.compare_a.findData(str(trained)))
    window.tabs.setCurrentIndex(2)
    window.start_test()
    wait_until(lambda: window.process.state() == QProcess.NotRunning, 30)
    assert not window.job_error, window.stderr_text
    test_text = window.comparison_status.text()
    window.games.setValue(2)
    window.start_match()
    wait_until(lambda: window.process.state() == QProcess.NotRunning, 60)
    assert not window.job_error, window.stderr_text
    QTest.qWait(100)
    window.grab().save(str(outputs / "比較画面.png"))
    # 新しいタブから実際に子プロセスを起動し、保存モデルが一覧へ戻ることを検証。
    window.tabs.setCurrentIndex(3)
    window.self_generations.setValue(1)
    window.self_games.setValue(2)
    window.self_plies.setValue(64)
    window.start_selfplay()
    wait_until(lambda: window.process.state() == QProcess.NotRunning, 60)
    assert not window.job_error, window.stderr_text
    assert list(MODELS.glob("selfplay_*.pt")), window.self_log.toPlainText()
    assert window.compare_a.currentData() == window.self_source.currentData()
    assert window.self_button.isEnabled()
    assert f"幅{expected_width}" in window.self_model_info.text(), window.self_model_info.text()
    assert not window.stop_selfplay.isEnabled()
    QTest.qWait(100)
    window.grab().save(str(outputs / "自己対局学習画面.png"))
    report = {"ui_move": window.moves, "training_history": window.chart.history, "test": test_text,
              "comparison": window.comparison_status.text(), "log": window.comparison_log.toPlainText(),
              "selfplay": window.self_status.text(), "selfplay_log": window.self_log.toPlainText(),
              "source": "自動生成した動作確認用の12局。実戦棋力を測る資料ではありません。"}
    (outputs / "画面操作の検証結果.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    window.result = (None, "検証終了")
    window.close()
    faulthandler.cancel_dump_traceback_later()
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
