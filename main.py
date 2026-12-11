#!/usr/bin/env python3
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import sys
from pathlib import Path

import numpy as np

from cloudshadow import shading as shading_mod
from cloudshadow.bench import run_bench
from cloudshadow.config import Config
from cloudshadow.data import (
    build_train_xy,
    feature_stats,
    generate_dataset,
    load_dataset,
    save_dataset,
)
from cloudshadow.model import MLP, max_param_diff
from cloudshadow.train import train_single, train_three
from cloudshadow.inspect import run_inspection, write_outputs
from cloudshadow.validate import (
    align_predictions,
    predict_heldout,
    rmse_vs_actual,
    write_predictions_csv,
    write_report,
)


def _out(cfg):
    p = Path(cfg.out_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def cmd_gen(cfg):
    out = _out(cfg)
    records = shading_mod.generate_records(cfg)
    shading_mod.write_csv(records, out / "shading_records.csv")
    ds = generate_dataset(cfg, records)
    X, _ = build_train_xy(ds, cfg)
    mean, std = feature_stats(X)
    save_dataset(ds, out / "dataset.npz", mean, std)
    dims = [X.shape[1], *cfg.hidden, 1]
    MLP(dims, np.random.default_rng(cfg.seed + 2)).save(out / "init_weights.npz")
    T = cfg.days * cfg.slots_per_day
    print(f"[生成] {len(records)} 段带屋顶编号的短时遮阴记录 -> {out/'shading_records.csv'}")
    print(f"[生成] {cfg.n_stations} 座屋顶电站 x {T} 个时次（10分钟级），训练 {cfg.n_stations * (T - cfg.holdout_days * cfg.slots_per_day)} 条站时样本")
    print(f"[生成] 初始权重 -> {out/'init_weights.npz'}（单席/三席共用）")


def _load_gen(cfg):
    out = _out(cfg)
    for name in ("dataset.npz", "init_weights.npz"):
        if not (out / name).exists():
            sys.exit(f"缺少 {out/name}，请先运行: python main.py gen")
    return load_dataset(out / "dataset.npz")


def cmd_train(cfg):
    out = _out(cfg)
    ds, mean, std = _load_gen(cfg)
    X, y = build_train_xy(ds, cfg)
    Xs = (X - mean) / std
    perms = [np.random.default_rng(cfg.seed + 100 + ep).permutation(len(Xs)) for ep in range(cfg.epochs)]

    single = MLP.load(out / "init_weights.npz")
    three = MLP.load(out / "init_weights.npz")
    ls = train_single(single, Xs, y, perms, cfg)
    lt = train_three(three, Xs, y, perms, cfg)
    single.save(out / "single_weights.npz")
    three.save(out / "three_weights.npz")

    for ep in range(cfg.epochs):
        print(f"[训练] epoch {ep + 1}/{cfg.epochs}  单席损失 {ls[ep]:.6f}  三席损失 {lt[ep]:.6f}")
    print(f"[训练] 训练后权重最大差异 {max_param_diff(single, three):.3e}")
    print(f"[训练] 权重 -> {out/'single_weights.npz'} / {out/'three_weights.npz'}")


def cmd_validate(cfg):
    out = _out(cfg)
    ds, mean, std = _load_gen(cfg)
    for name in ("single_weights.npz", "three_weights.npz"):
        if not (out / name).exists():
            sys.exit(f"缺少 {out/name}，请先运行: python main.py train")
    single = MLP.load(out / "single_weights.npz")
    three = MLP.load(out / "three_weights.npz")

    print("[验证] 云图乱序回传：基础延迟 0~4 时次，高功率电站额外拖 3~9 个时次")
    pred_s = predict_heldout(single, ds, cfg, mean, std, delayed=True)
    pred_t = predict_heldout(three, ds, cfg, mean, std, delayed=True)
    pred_oracle = predict_heldout(single, ds, cfg, mean, std, delayed=False)

    write_predictions_csv(pred_s, ds, out / "predictions_single.csv")
    write_predictions_csv(pred_t, ds, out / "predictions_three.csv")

    report = align_predictions(pred_s, pred_t)
    report.update(
        tolerance_kw=cfg.tol_kw,
        rmse_single_kw=rmse_vs_actual(pred_s, ds, cfg),
        rmse_three_kw=rmse_vs_actual(pred_t, ds, cfg),
        rmse_single_oracle_kw=rmse_vs_actual(pred_oracle, ds, cfg),
        rmse_single_high_power_kw=rmse_vs_actual(pred_s, ds, cfg, high_power_only=True),
        rmse_single_high_power_oracle_kw=rmse_vs_actual(pred_oracle, ds, cfg, high_power_only=True),
    )
    report["pass"] = (
        report["max_abs_diff_kw"] <= cfg.tol_kw
        and report["n_single_only"] == 0
        and report["n_three_only"] == 0
    )
    write_report(report, out / "alignment_report.json")

    print(f"[验证] 留出集按站号+时次对齐 {report['n_matched']} 条（单席独有 {report['n_single_only']}，三席独有 {report['n_three_only']}）")
    print(f"[验证] 三席 vs 单席 最大差距 {report['max_abs_diff_kw']:.6f} kW，均值 {report['mean_abs_diff_kw']:.6f} kW，容差 {cfg.tol_kw} kW")
    print(f"[验证] 留出集 RMSE：单席 {report['rmse_single_kw']:.3f} kW，三席 {report['rmse_three_kw']:.3f} kW，云图即时到达参考 {report['rmse_single_oracle_kw']:.3f} kW")
    print(f"[验证] 高功率电站 RMSE：延迟回传 {report['rmse_single_high_power_kw']:.3f} kW，即时到达 {report['rmse_single_high_power_oracle_kw']:.3f} kW")
    print(f"[验证] 报告 -> {out/'alignment_report.json'}  结果: {'通过' if report['pass'] else '不通过'}")
    return report["pass"]


def cmd_inspect(cfg):
    out = _out(cfg)
    ds, mean, std = _load_gen(cfg)
    for name in ("single_weights.npz",):
        if not (out / name).exists():
            sys.exit(f"缺少 {out/name}，请先运行: python main.py train")
    model = MLP.load(out / "single_weights.npz")
    report, items, _tickets, board, _preds = run_inspection(cfg, model, ds, mean, std)
    write_outputs(out, report, items, board)

    print(f"[抽验] 抽验清单 {report['n_items']} 条（选站/选帧按本次预测核对: {'一致' if report['selection_reproducible'] else '不一致'}）")
    print(f"[抽验] 打乱混批 vs 逐帧独推 首次遮挡概率最大偏差 {report['batch_vs_single_max_diff']:.6f}（容差 {cfg.batch_prob_tol}）")
    marks = report["marks"]
    print(f"[抽验] 手工标线 {marks['n_signed']} 处，最大偏移 {marks['max_mark_offset_px']:.2f}px（上限 {cfg.mark_tol_px}px），问题 {len(marks['problems'])} 项")
    print(f"[抽验] 迟回照片 {len(report['late_edition_items'])} 帧；已签注条目底图绑定完好: {'是' if report['signed_items_intact_after_late_arrival'] else '否'}；巡核单冻结: {'是' if report['tickets_frozen'] else '否'}（{report['tickets_frozen_probs_affected']} 张随模型改写会变的单据仍锁住取样值）")
    b = report["boundary"]
    print(f"[抽验] 归属边界 {b['n_pairs']} 格：重复标注 {b['n_duplicate']} 格，需补核 {b['n_recheck']} 格（逐站独推验收 {b['n_recheck_accepted']} 格）")
    r = report["render"]
    print(f"[抽验] {r['workers']} 核并发 {r['n_scenarios']} 场景渲染 P95 {r['p95_ms']:.1f}ms（上限 {r['target_p95_ms']}ms，底图全部正确: {'是' if r['all_correct_frames'] else '否'}）")
    print(f"[抽验] 报告 -> {out/'inspection_report.json'}  结果: {'通过' if report['pass'] else '不通过'}")
    return report["pass"]


def cmd_bench(cfg):
    out = _out(cfg)
    ds, mean, std = _load_gen(cfg)
    X, y = build_train_xy(ds, cfg)
    Xs = (X - mean) / std
    dims = [Xs.shape[1], *cfg.hidden, 1]
    res = run_bench(cfg, Xs, y, dims)
    ok = min(res.values()) >= cfg.throughput_target_per_min
    print(f"[基准] 单席 {res['single']:,.0f} 条/分钟，三席 {res['three']:,.0f} 条/分钟，目标 >= {cfg.throughput_target_per_min:,} 条/分钟  结果: {'通过' if ok else '不通过'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description="云影-屋顶功率对照训练工具：单席 vs 三席分训，云图乱序回传模拟")
    ap.add_argument("cmd", choices=["gen", "train", "validate", "bench", "inspect", "all"])
    ap.add_argument("--out", default=Config.out_dir, help="产物目录（默认 out/）")
    args = ap.parse_args()
    cfg = Config(out_dir=args.out)

    if args.cmd == "gen":
        cmd_gen(cfg)
        return 0
    if args.cmd == "train":
        cmd_train(cfg)
        return 0
    if args.cmd == "validate":
        return 0 if cmd_validate(cfg) else 1
    if args.cmd == "bench":
        return 0 if cmd_bench(cfg) else 1
    if args.cmd == "inspect":
        return 0 if cmd_inspect(cfg) else 1

    cmd_gen(cfg)
    cmd_train(cfg)
    ok_v = cmd_validate(cfg)
    ok_b = cmd_bench(cfg)
    ok_i = cmd_inspect(cfg)
    print(f"[汇总] 对齐核对 {'通过' if ok_v else '不通过'}，吞吐 {'通过' if ok_b else '不通过'}，抽验 {'通过' if ok_i else '不通过'}")
    return 0 if (ok_v and ok_b and ok_i) else 1


if __name__ == "__main__":
    sys.exit(main())
