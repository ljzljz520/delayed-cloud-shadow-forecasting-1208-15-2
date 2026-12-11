import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cloudshadow.config import Config
from main import cmd_bench, cmd_gen, cmd_inspect, cmd_train, cmd_validate


def _small_cfg(out_dir):
    return Config(
        n_stations=12,
        days=8,
        holdout_days=2,
        epochs=2,
        batch_size=256,
        out_dir=str(out_dir),
    )


def test_end_to_end(tmp_path):
    cfg = _small_cfg(tmp_path)
    cmd_gen(cfg)
    cmd_train(cfg)
    assert cmd_validate(cfg), "三席与单席对齐差距超过容差"
    assert cmd_bench(cfg), "吞吐低于 4 万条/分钟"


def test_alignment_report_values(tmp_path):
    import json

    cfg = _small_cfg(tmp_path)
    cmd_gen(cfg)
    cmd_train(cfg)
    assert cmd_validate(cfg)
    report = json.loads((tmp_path / "alignment_report.json").read_text())
    assert report["n_matched"] == cfg.n_stations * cfg.holdout_days * cfg.slots_per_day
    assert report["n_single_only"] == 0 and report["n_three_only"] == 0
    assert report["max_abs_diff_kw"] <= cfg.tol_kw


def _trained_small(tmp_path):
    cfg = _small_cfg(tmp_path)
    cmd_gen(cfg)
    cmd_train(cfg)
    return cfg


def test_inspection_runs(tmp_path):
    import json

    cfg = _trained_small(tmp_path)
    assert cmd_inspect(cfg)
    report = json.loads((tmp_path / "inspection_report.json").read_text())
    # 小配置的候选事件少于抽验上限；真实数据（24 站）恰好凑满 36 条。
    assert 1 <= report["n_items"] <= cfg.inspection_top_k
    assert report["selection_reproducible"]
    assert report["batch_vs_single_max_diff"] <= cfg.batch_prob_tol
    assert report["marks"]["n_signed"] == report["n_items"]
    assert report["marks"]["max_mark_offset_px"] <= cfg.mark_tol_px
    assert report["marks"]["min_wrong_edition_offset_px"] > cfg.mark_tol_px
    assert report["signed_items_intact_after_late_arrival"]
    assert report["tickets_frozen"]
    assert report["render"]["all_correct_frames"]
    assert report["render"]["p95_ms"] <= cfg.render_p95_ms
    assert report["boundary"]["n_duplicate"] >= 1
    assert report["boundary"]["n_recheck_accepted"] >= 1


def test_inspection_selection_bound_to_prediction(tmp_path):
    from cloudshadow.data import load_dataset
    from cloudshadow.inspect import model_digest, predict_digest, select_items
    from cloudshadow.model import MLP
    from cloudshadow.validate import predict_heldout

    cfg = _trained_small(tmp_path)
    ds, mean, std = load_dataset(tmp_path / "dataset.npz")
    model = MLP.load(tmp_path / "single_weights.npz")
    preds = predict_heldout(model, ds, cfg, mean, std, delayed=True)
    items = select_items(preds, ds, cfg, model)

    # 用同一预测重挑：条目与底图逐项一致。
    again = select_items(preds, ds, cfg, model)
    assert [(i.rooftop_id, i.onset_slot, i.frame, i.base_frame_digest) for i in items] == [
        (i.rooftop_id, i.onset_slot, i.frame, i.base_frame_digest) for i in again
    ]

    # 换一份预测：至少一条条目应改变，证明清单确实绑定本次预测。
    other = predict_heldout(model, ds, cfg, mean, std, delayed=True, seed=778)
    assert predict_digest(other) != predict_digest(preds)
    items_other = select_items(other, ds, cfg, model)
    assert [(i.rooftop_id, i.onset_slot, i.frame) for i in items] != [
        (i.rooftop_id, i.onset_slot, i.frame) for i in items_other
    ] or len(items) != len(items_other)


def test_late_frame_does_not_mutate_signed_item(tmp_path):
    from cloudshadow.data import load_dataset
    from cloudshadow.inspect import (
        apply_late_arrival,
        select_items,
        sign_item,
        validate_marks,
    )
    from cloudshadow.model import MLP
    from cloudshadow.validate import predict_heldout

    cfg = _trained_small(tmp_path)
    ds, mean, std = load_dataset(tmp_path / "dataset.npz")
    model = MLP.load(tmp_path / "single_weights.npz")
    preds = predict_heldout(model, ds, cfg, mean, std, delayed=True)
    item, pending = select_items(preds, ds, cfg, model)[:2]

    sign_item(item, cfg)
    digest_before = item.base_frame_digest
    mark_before = (item.mark_x, item.mark_y)

    apply_late_arrival(item, cfg, edition=1)
    assert item.base_frame_digest == digest_before
    assert (item.mark_x, item.mark_y) == mark_before
    assert item.signed_frame_digest == digest_before

    apply_late_arrival(pending, cfg, edition=1)
    sign_item(pending, cfg)
    assert pending.signed_edition == 0
    assert pending.signed_frame_digest == pending.base_frame_digest

    report = validate_marks([item, pending], cfg)
    assert report["pass"]


def test_ground_ticket_freezes_model_state(tmp_path):
    from cloudshadow.data import load_dataset
    from cloudshadow.inspect import (
        _perturb_copy,
        issue_ticket,
        model_digest,
        select_items,
        tickets_hold_frozen_state,
    )
    from cloudshadow.model import MLP
    from cloudshadow.validate import predict_heldout

    cfg = _trained_small(tmp_path)
    ds, mean, std = load_dataset(tmp_path / "dataset.npz")
    model = MLP.load(tmp_path / "single_weights.npz")
    preds = predict_heldout(model, ds, cfg, mean, std, delayed=True)
    item = select_items(preds, ds, cfg, model)[0]

    ticket = issue_ticket(item, ds, cfg, model, mean, std)
    issue_digest = model_digest(model)
    mutated = _perturb_copy(model)
    anchored, _affected = tickets_hold_frozen_state(
        [ticket], issue_digest, mutated, ds, cfg, mean, std
    )
    assert anchored
    assert ticket.frozen_model_digest == issue_digest


def test_render_binding_is_deterministic():
    from cloudshadow.frames import frame_digest, render_frame
    from cloudshadow.inspect import reference_mark

    cfg = Config()
    a = render_frame(3, 4200, 0, cfg.render_size)
    b = render_frame(3, 4200, 0, cfg.render_size)
    assert frame_digest(a) == frame_digest(b)
    # 晚回版必须与原底图不同，才能检验签注是否锚错。
    assert frame_digest(a) != frame_digest(render_frame(3, 4200, 1, cfg.render_size))
    x0, y0 = reference_mark(3, 4200, 0, cfg)
    x1, y1 = reference_mark(3, 4200, 1, cfg)
    assert ((x0 - x1) ** 2 + (y0 - y1) ** 2) ** 0.5 > cfg.mark_tol_px


def test_boundary_board_separates_duplicate_and_recheck(tmp_path):
    from cloudshadow.data import load_dataset
    from cloudshadow.inspect import build_boundary_board, grid_adjacent_pairs
    from cloudshadow.model import MLP
    from cloudshadow.validate import predict_heldout

    cfg = _trained_small(tmp_path)
    ds, mean, std = load_dataset(tmp_path / "dataset.npz")
    model = MLP.load(tmp_path / "single_weights.npz")
    delayed = predict_heldout(model, ds, cfg, mean, std, delayed=True)
    oracle = predict_heldout(model, ds, cfg, mean, std, delayed=False)
    board = build_boundary_board(delayed, oracle, ds, cfg)

    assert len(board) == len(grid_adjacent_pairs(cfg.n_stations))
    dups = [r for r in board if r["kind"] == "duplicate"]
    rechecks = [r for r in board if r["kind"] == "recheck"]
    assert dups and rechecks, "抽验榜未能同时分出重复标注与需补核"
    for r in dups:
        # 重复标注必是相邻时次
        assert r["dt_slots"] <= cfg.boundary_dup_window_slots
    for r in rechecks:
        assert cfg.boundary_move_min_slots <= r["dt_slots"] <= cfg.boundary_move_max_slots
    accepted = [r for r in rechecks if r["accepted"]]
    assert accepted, "没有任何真实需核件通过独立通道验收"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        test_end_to_end(Path(d))
    with tempfile.TemporaryDirectory() as d:
        test_alignment_report_values(Path(d))
    with tempfile.TemporaryDirectory() as d:
        test_inspection_runs(Path(d))
    with tempfile.TemporaryDirectory() as d:
        test_inspection_selection_bound_to_prediction(Path(d))
    with tempfile.TemporaryDirectory() as d:
        test_late_frame_does_not_mutate_signed_item(Path(d))
    with tempfile.TemporaryDirectory() as d:
        test_ground_ticket_freezes_model_state(Path(d))
    test_render_binding_is_deterministic()
    with tempfile.TemporaryDirectory() as d:
        test_boundary_board_separates_duplicate_and_recheck(Path(d))
    print("OK")
