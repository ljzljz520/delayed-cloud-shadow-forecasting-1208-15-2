import csv
import json

import numpy as np

from .data import build_features, train_end_slot
from .feed import StaleFeed, build_events


def predict_heldout(model, ds, cfg, mean, std, delayed, seed=777):
    T = cfg.days * cfg.slots_per_day
    t0 = train_end_slot(cfg)
    slots = np.arange(t0, T)
    S = cfg.n_stations
    feed = StaleFeed(build_events(ds, cfg, slots, delayed, seed), S) if delayed else None
    st_idx = np.arange(S)
    preds = {}
    for t in slots:
        if delayed:
            feed.advance(int(t))
            cov, odp = feed.current()
            X = build_features(ds, cfg, st_idx, np.full(S, t), cover=cov, odepth=odp)
        else:
            X = build_features(ds, cfg, st_idx, np.full(S, t))
        out = model.predict((X - mean) / std)[:, 0] * ds["cap"]
        for s in range(S):
            preds[(f"RT-{s:02d}", int(t))] = float(out[s])
    return preds


def align_predictions(pred_single, pred_three):
    keys_s, keys_t = set(pred_single), set(pred_three)
    common = sorted(keys_s & keys_t)
    d = np.array([abs(pred_single[k] - pred_three[k]) for k in common]) if common else np.zeros(1)
    return {
        "n_single": len(keys_s),
        "n_three": len(keys_t),
        "n_matched": len(common),
        "n_single_only": len(keys_s - keys_t),
        "n_three_only": len(keys_t - keys_s),
        "max_abs_diff_kw": float(d.max()),
        "mean_abs_diff_kw": float(d.mean()),
        "p99_abs_diff_kw": float(np.quantile(d, 0.99)),
    }


def rmse_vs_actual(preds, ds, cfg, high_power_only=False):
    se, n = 0.0, 0
    for (rid, t), v in preds.items():
        s = int(rid.split("-")[1])
        if high_power_only and ds["cap"][s] < cfg.high_power_kw:
            continue
        se += (v - float(ds["power_kw"][s, t])) ** 2
        n += 1
    return float(np.sqrt(se / max(n, 1)))


def write_predictions_csv(preds, ds, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rooftop_id", "slot", "pred_kw", "actual_kw"])
        for rid, t in sorted(preds):
            s = int(rid.split("-")[1])
            w.writerow([rid, t, f"{preds[(rid, t)]:.6f}", f"{float(ds['power_kw'][s, t]):.6f}"])


def write_report(report, path):
    with open(path, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
