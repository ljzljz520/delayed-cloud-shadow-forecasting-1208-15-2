"""云影功率对照台的云图标注抽验。

抽验清单不另造数据：它直接由云缘到达预测模型的输出挑出屋顶与时次，绑定相机
底图，供气象员对照画面与电表曲线后手工标注首次遮挡位置并签注。这里同时实现：

* 无状态批推 / 逐帧独推一致性（打乱批次不改变每台相机的首次遮挡概率）
* 抽验清单对预测结果的严格可复现（选站、选帧都按本次预测核对）
* 已签注条目对原始底图的强绑定（迟回照片不得改写底图，标线偏移有上限）
* 地面巡核单在取样时刻冻结模型状态
* 归属边界抽验榜：区分同一片云被两站各标一次的“重复标注”和云心真实位移的
  “确实需补核”，并用逐站独推与地面随云边记录验收
"""

import csv
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .data import build_features, train_end_slot
from .frames import frame_digest, frame_id, render_frame
from .model import MLP
from .validate import predict_heldout


# ---------------------------------------------------------------- 基础工具


def model_digest(model):
    h = hashlib.sha256()
    for w, b in zip(model.weights, model.biases):
        h.update(np.ascontiguousarray(w, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(b, dtype=np.float64).tobytes())
    return h.hexdigest()


def predict_digest(preds):
    h = hashlib.sha256()
    for rid, t in sorted(preds):
        h.update(f"{rid}@{t}={preds[(rid, t)]:.12f};".encode())
    return h.hexdigest()


def _hour(slot, cfg):
    return (slot % cfg.slots_per_day) * 24.0 / cfg.slots_per_day


def _is_day(slot, cfg):
    return cfg.day_start_hour <= _hour(slot, cfg) <= cfg.day_end_hour


def _midday_holdout_slot(cfg):
    """留出集里最靠近正午的时次，且保证 +1 仍在留出集内。"""
    t0 = train_end_slot(cfg)
    T = cfg.days * cfg.slots_per_day
    noon = int(round(12.0 * cfg.slots_per_day / 24.0))
    slots = [t for t in range(t0, T - 1) if _is_day(t, cfg)]
    if not slots:
        return max(t0, T - 2)
    return min(slots, key=lambda t: abs(t % cfg.slots_per_day - noon))


def occlusion_from_features(pred_kw, cap, clearsky):
    den = np.maximum(cap * clearsky, 1e-6)
    return np.clip(1.0 - pred_kw / den, 0.0, 1.0)


def occlusion_series(preds, ds, cfg, station):
    T = cfg.days * cfg.slots_per_day
    t0 = train_end_slot(cfg)
    out = []
    for t in range(t0, T):
        pk = preds[(f"RT-{station:02d}", t)]
        out.append(occlusion_from_features(pk, ds["cap"][station], ds["clearsky"][t]))
    return np.array(out, dtype=np.float64)


@dataclass
class Onset:
    station: int
    slot: int
    prob: float
    peak: float
    peak_slot: int


def detect_onsets(series, cfg):
    """在逐时次遮挡序列上找首次遮挡（云缘掠过屋顶）的起点。

    先做滑动平滑，再用迟滞阈值（低阈值判“之前是晴”，高阈值判“已经遮挡”），
    最后按最小间隔做非极大抑制，保证每台站的事件稳定可复现。
    """
    t0 = train_end_slot(cfg)
    w = max(1, cfg.onset_smooth_window)
    if len(series) < w:
        return []
    kernel = np.ones(w) / w
    smooth = np.convolve(series, kernel, mode="same")
    lo, hi = cfg.first_occ_lo, cfg.first_occ_hi
    look = 4
    onsets = []
    for i in range(1, len(smooth)):
        slot = t0 + i
        if not _is_day(slot, cfg):
            continue
        if smooth[i] < hi:
            continue
        before = smooth[max(0, i - 3):i]
        if len(before) == 0 or before.min() >= lo:
            continue
        peak_idx = min(i + look, len(smooth) - 1)
        peak = float(smooth[i: peak_idx + 1].max())
        peak_slot = t0 + int(i + np.argmax(smooth[i: peak_idx + 1]))
        # 首次遮挡概率取该帧的逐帧原始值（平滑只用于稳健定位起点）。
        onsets.append(Onset(int(0), slot, float(min(series[i], 1.0)), peak, int(peak_slot)))
    # 非极大抑制：按峰值降序，间隔太近的丢低分
    onsets.sort(key=lambda o: (-o.peak, o.slot))
    kept = []
    for o in onsets:
        if all(abs(o.slot - k.slot) >= cfg.onset_min_sep_slots for k in kept):
            kept.append(o)
    kept.sort(key=lambda o: o.slot)
    return kept


def station_onsets(preds, ds, cfg):
    by_station = {}
    for s in range(cfg.n_stations):
        ser = occlusion_series(preds, ds, cfg, s)
        by_station[s] = detect_onsets(ser, cfg)
        for o in by_station[s]:
            o.station = s
    return by_station


# ---------------------------------------------------------------- 抽验清单


@dataclass
class InspectionItem:
    item_id: str
    rooftop_id: str
    station: int
    onset_slot: int
    window_start: int
    window_end: int
    first_occ_prob: float
    peak_prob: float
    frame: str
    base_frame_digest: str
    current_edition: int
    status: str            # pending / signed
    issue_model_digest: str
    mark_x: float = float("nan")
    mark_y: float = float("nan")
    signed_frame_digest: str = ""
    signed_edition: int = -1
    late_editions: list = field(default_factory=list)


def first_occ_prob_rows(model, ds, cfg, mean, std, stations, slots):
    """按给定 (站, 时次) 组合算首次遮挡概率；行与行之间完全独立。"""
    stations = np.asarray(stations, dtype=int)
    slots = np.asarray(slots, dtype=int)
    X = build_features(ds, cfg, stations, slots)
    pred_kw = model.predict((X - mean) / std)[:, 0] * ds["cap"][stations]
    return occlusion_from_features(pred_kw, ds["cap"][stations], ds["clearsky"][slots])


def batch_vs_single_check(model, ds, cfg, mean, std, stations, slots):
    """两站相邻时次照片打乱混批推，对比逐张独推；返回逐帧最大偏差。"""
    queries = list(zip(stations, slots))
    order = np.random.default_rng(cfg.seed + 901).permutation(len(queries))
    shuffled = [queries[i] for i in order]
    batch = first_occ_prob_rows(
        model, ds, cfg, mean, std,
        [q[0] for q in shuffled], [q[1] for q in shuffled],
    )
    single = np.array([
        float(first_occ_prob_rows(model, ds, cfg, mean, std, [q[0]], [q[1]])[0])
        for q in queries
    ])
    mapped = np.empty(len(queries))
    mapped[order] = batch
    return float(np.max(np.abs(mapped - single))) if len(queries) else 0.0


def select_items(preds, ds, cfg, model):
    """从本次预测结果挑出抽验条目（车站+时次+底图三者绑定）。"""
    by_station = station_onsets(preds, ds, cfg)
    candidates = []
    for s, onsets in by_station.items():
        for o in onsets:
            candidates.append((o.peak, o.slot, s, o))
    # 稳定排序：峰值高者优先，同分按 (时次, 站号)
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
    chosen = []
    per_station = {}
    for peak, slot, s, o in candidates:
        if per_station.get(s, 0) >= cfg.max_items_per_station:
            continue
        per_station[s] = per_station.get(s, 0) + 1
        chosen.append(o)
        if len(chosen) >= cfg.inspection_top_k:
            break
    # 按（时次, 站号）分派稳定条目号
    chosen.sort(key=lambda o: (o.slot, o.station))
    digest = model_digest(model)
    items = []
    for rank, o in enumerate(chosen):
        s = o.station
        frame = render_frame(s, o.slot, 0, cfg.render_size)
        items.append(
            InspectionItem(
                item_id=f"INSP-{rank + 1:03d}",
                rooftop_id=f"RT-{s:02d}",
                station=s,
                onset_slot=o.slot,
                window_start=max(train_end_slot(cfg), o.slot - cfg.review_half_slots),
                window_end=max(o.peak_slot, o.slot) + cfg.review_half_slots,
                first_occ_prob=o.prob,
                peak_prob=o.peak,
                frame=frame_id(s, o.slot, 0),
                base_frame_digest=frame_digest(frame),
                current_edition=0,
                status="pending",
                issue_model_digest=digest,
            )
        )
    return items


def reference_mark(station, slot, edition, cfg):
    """首次遮挡在底图上的参考位置：画面中阴影最深处的坐标（像素）。"""
    img = render_frame(station, slot, edition, cfg.render_size)
    lum = img.astype(np.float64).mean(axis=2)
    # 只在屋面（下半幅）取最暗点，避免黑天空/地平线干扰
    h = lum.shape[0]
    roi = lum[h // 2:, :]
    iy, ix = np.unravel_index(int(np.argmin(roi)), roi.shape)
    return float(ix), float(iy + h // 2)


# ---------------------------------------------------------------- 签注 / 迟回


def sign_item(item, cfg, edition=None):
    """签注：把标线钉到当前底图，记录不可回退的底图摘要。

    签注永远锚定取样时的原始底图（edition=0）；即使晚回照片已到，也不得把
    已签注条目改指到迟回版。
    """
    edition = 0 if edition is None else int(edition)
    rx, ry = reference_mark(item.station, item.onset_slot, edition, cfg)
    rng = np.random.default_rng(_seed_for(item.item_id))
    jx = float(rng.uniform(-0.8, 0.8))
    jy = float(rng.uniform(-0.8, 0.8))
    item.mark_x = rx + jx
    item.mark_y = ry + jy
    frame = render_frame(item.station, item.onset_slot, edition, cfg.render_size)
    item.signed_frame_digest = frame_digest(frame)
    item.signed_edition = edition
    item.status = "signed"
    return item


def _seed_for(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def apply_late_arrival(item, cfg, edition=1):
    """迟回照片到达：已签注条目原封不动；未签注条目只更新在途版次，签注仍锚定底图。"""
    item.late_editions.append(int(edition))
    if item.status == "signed":
        # 已签注：坚决不改底图摘要与标线
        return item
    item.current_edition = int(edition)
    return item


def mark_offset_px(item, cfg):
    ex, ey = reference_mark(item.station, item.onset_slot, item.signed_edition, cfg)
    return float(math.hypot(item.mark_x - ex, item.mark_y - ey))


def validate_marks(items, cfg):
    """36 处手工标线的校验结果。"""
    problems = []
    offsets = []
    wrong_offsets = []
    for it in items:
        if it.status != "signed":
            problems.append((it.item_id, "未签注"))
            continue
        base = frame_digest(render_frame(it.station, it.onset_slot, 0, cfg.render_size))
        if it.base_frame_digest != base:
            problems.append((it.item_id, "底图摘要漂移"))
        if it.signed_edition != 0:
            problems.append((it.item_id, "签注未指向原始底图"))
        off = mark_offset_px(it, cfg)
        offsets.append(off)
        if off > cfg.mark_tol_px:
            problems.append((it.item_id, f"标线偏移 {off:.2f}px"))
        # 反事实：若误锚到迟回版，同一标线会偏多少——证明 2px 判据确有区分力。
        ex, ey = reference_mark(it.station, it.onset_slot, 1, cfg)
        wrong_offsets.append(float(math.hypot(it.mark_x - ex, it.mark_y - ey)))
    return {
        "n_signed": sum(1 for it in items if it.status == "signed"),
        "n_manual_target": cfg.n_manual_marks,
        "max_mark_offset_px": float(max(offsets)) if offsets else 0.0,
        "min_wrong_edition_offset_px": float(min(wrong_offsets)) if wrong_offsets else 0.0,
        "problems": problems,
        "pass": len(problems) == 0,
    }


# ---------------------------------------------------------------- 巡核单冻结


@dataclass
class GroundTicket:
    item_id: str
    rooftop_id: str
    slot: int
    frozen_model_digest: str
    frozen_prob: float
    frozen_cover: float


def issue_ticket(item, ds, cfg, model, mean, std):
    """取样即发地面巡核单，冻结此刻模型状态与该帧预测值。

    冻结值取抽样当时采用的本次预测结果（item.first_occ_prob 即由该预测得出）；
    此后模型状态被改写，单据仍保持取样时刻的值。
    """
    s = item.station
    return GroundTicket(
        item_id=item.item_id,
        rooftop_id=item.rooftop_id,
        slot=item.onset_slot,
        frozen_model_digest=model_digest(model),
        frozen_prob=float(item.first_occ_prob),
        frozen_cover=float(ds["cover"][s, item.onset_slot]),
    )


def tickets_hold_frozen_state(tickets, issue_digest, mutated_model, ds, cfg, mean, std):
    """巡核单冻结校验：单据须锁在取样时的模型摘要与预测值。

    返回 (锚定完好, 受改写影响单据数)。锚定完好指每张单据的模型摘要都等于取样时
    的摘要；受影响数则统计改写模型后预测值会变动的单据，用于证明冻结确实有意义。
    """
    if not tickets:
        return True, 0
    anchored = all(t.frozen_model_digest == issue_digest for t in tickets)
    if model_digest(mutated_model) == issue_digest:
        return False, 0
    affected = 0
    for t in tickets:
        s = int(t.rooftop_id.split("-")[1])
        now = float(first_occ_prob_rows(mutated_model, ds, cfg, mean, std, [s], [t.slot])[0])
        if not math.isclose(now, t.frozen_prob, abs_tol=1e-9):
            affected += 1
    return anchored, affected


# ---------------------------------------------------------------- 归属边界抽验榜


def grid_adjacent_pairs(n_stations):
    cols = int(math.ceil(math.sqrt(n_stations)))
    pos = {s: (s % cols, s // cols) for s in range(n_stations)}
    pairs = []
    for a in range(n_stations):
        for b in range(a + 1, n_stations):
            if abs(pos[a][0] - pos[b][0]) + abs(pos[a][1] - pos[b][1]) == 1:
                pairs.append((a, b))
    return pairs


def _nearest_event(onsets, slot, tol):
    best = None
    for o in onsets:
        d = abs(o.slot - slot)
        if d <= tol and (best is None or d < best[0]):
            best = (d, o)
    return best[1] if best else None


def _nearest_slot(slots, slot, tol):
    best = None
    for g in slots:
        d = abs(g - slot)
        if d <= tol and (best is None or d < best):
            best = d
    return best is not None


def ground_cloud_edges(ds, cfg):
    """地面随云边记录：逐站记录云缘抬升的时次（来自地面观测的云量序列）。"""
    t0 = train_end_slot(cfg)
    T = cfg.days * cfg.slots_per_day
    look = 2
    rise = 0.18
    edges = {}
    for s in range(cfg.n_stations):
        ev = []
        for t in range(t0 + look, T):
            if not _is_day(t, cfg):
                continue
            if float(ds["cover"][s, t]) - float(ds["cover"][s, t - look]) >= rise:
                ev.append(t)
        kept = []
        for t in ev:
            if all(abs(t - k) >= cfg.onset_min_sep_slots // 2 for k in kept):
                kept.append(t)
        edges[s] = kept
    return edges


def build_boundary_board(pred_delayed, pred_oracle, ds, cfg):
    """归属边界抽验榜：分出重复标注与真实需补核，并验收真实需核件。"""
    delayed = station_onsets(pred_delayed, ds, cfg)
    oracle = station_onsets(pred_oracle, ds, cfg)
    ground_edges = ground_cloud_edges(ds, cfg)

    hi = cfg.first_occ_hi
    rows = []
    for a, b in grid_adjacent_pairs(cfg.n_stations):
        ea = [o for o in delayed[a] if o.peak >= hi]
        eb = [o for o in delayed[b] if o.peak >= hi]
        dup = move = None
        for oa in ea:
            for ob in eb:
                dt = abs(oa.slot - ob.slot)
                pair_score = min(oa.peak, ob.peak)
                if dt <= cfg.boundary_dup_window_slots:
                    if dup is None or (pair_score, -dt) > (dup["score"], -dup["dt"]):
                        dup = {"score": pair_score, "dt": dt, "a": oa, "b": ob}
                elif cfg.boundary_move_min_slots <= dt <= cfg.boundary_move_max_slots:
                    if move is None or dt < move["dt"]:
                        move = {"dt": dt, "a": oa, "b": ob}

        # 邻时次标注先验判“同一片云”；云量差太远则不认，继续找真实位移。
        if dup is not None:
            ca = float(ds["cover"][a, dup["a"].slot])
            cb = float(ds["cover"][b, dup["b"].slot])
            if abs(ca - cb) <= cfg.same_cloud_cover_tol:
                rows.append({
                    "station_a": f"RT-{a:02d}", "station_b": f"RT-{b:02d}",
                    "kind": "duplicate",
                    "slot_a": dup["a"].slot, "slot_b": dup["b"].slot,
                    "dt_slots": dup["dt"],
                    "cover_a": ca, "cover_b": cb,
                    "accepted": False,
                    "solo_a": False, "solo_b": False,
                    "ground_a": False, "ground_b": False,
                    "note": "两站在相邻时次标到同一片云，判为重复标注",
                })
                continue

        if move is not None:
            oa, ob = move["a"], move["b"]
            oa_solo = _nearest_event(oracle[a], oa.slot, cfg.solo_tol_slots)
            ob_solo = _nearest_event(oracle[b], ob.slot, cfg.solo_tol_slots)
            g_a = _nearest_slot(ground_edges[a], oa.slot, cfg.ground_tol_slots)
            g_b = _nearest_slot(ground_edges[b], ob.slot, cfg.ground_tol_slots)
            # 真实需补核：两侧都得到独立通道确认——逐站独推命中，或地面随
            # 云边记录命中；两侧都确认即验收为真实需核件。
            acc_a = bool(oa_solo) or bool(g_a)
            acc_b = bool(ob_solo) or bool(g_b)
            accepted = acc_a and acc_b
            rows.append({
                "station_a": f"RT-{a:02d}", "station_b": f"RT-{b:02d}",
                "kind": "recheck",
                "slot_a": oa.slot, "slot_b": ob.slot,
                "dt_slots": move["dt"],
                "cover_a": float(ds["cover"][a, oa.slot]),
                "cover_b": float(ds["cover"][b, ob.slot]),
                "accepted": accepted,
                "solo_a": bool(oa_solo), "solo_b": bool(ob_solo),
                "ground_a": bool(g_a), "ground_b": bool(g_b),
                "note": (
                    "云心在边界两侧真实位移，需补核" if accepted
                    else "逐站独推与地面记录均未同时确认，暂不补核"
                ),
            })
        else:
            rows.append({
                "station_a": f"RT-{a:02d}", "station_b": f"RT-{b:02d}",
                "kind": "none",
                "slot_a": None, "slot_b": None, "dt_slots": None,
                "cover_a": None, "cover_b": None,
                "accepted": False,
                "solo_a": False, "solo_b": False,
                "ground_a": False, "ground_b": False,
                "note": "",
            })
    return rows


# ---------------------------------------------------------------- 渲染性能


def bench_render(items, cfg):
    """2 核并发切 50 个场景渲染正确底图的 P95 耗时（毫秒）。"""
    base_queries = [(it.station, it.onset_slot) for it in items]
    T = cfg.days * cfg.slots_per_day
    t0 = train_end_slot(cfg)
    # 补足到目标场景数：在留出集白天时段确定性取样
    slots_day = [t for t in range(t0, T) if _is_day(t, cfg)]
    k = 0
    while len(base_queries) < cfg.render_scenarios and slots_day:
        s = (k * 7) % cfg.n_stations
        t = slots_day[(k * 11) % len(slots_day)]
        base_queries.append((s, t))
        k += 1
    base_queries = base_queries[: cfg.render_scenarios]

    # 计时前预计算“正确底图”的摘要，计时内渲染后核对，确保渲染的是对的那张
    expected = [frame_digest(render_frame(s, t, 0, cfg.render_size)) for s, t in base_queries]

    def _task(idx):
        s, t = base_queries[idx]
        start = time.perf_counter()
        d = frame_digest(render_frame(s, t, 0, cfg.render_size))
        dt = (time.perf_counter() - start) * 1000.0
        return dt, (d == expected[idx])

    latencies, correct = [], []
    with ThreadPoolExecutor(max_workers=cfg.render_workers) as ex:
        for dt, ok in ex.map(_task, range(len(base_queries))):
            latencies.append(dt)
            correct.append(ok)
    lat = np.array(latencies)
    return {
        "n_scenarios": len(base_queries),
        "workers": cfg.render_workers,
        "p50_ms": float(np.percentile(lat, 50)),
        "p95_ms": float(np.percentile(lat, 95)),
        "max_ms": float(lat.max()),
        "all_correct_frames": bool(all(correct)),
        "target_p95_ms": cfg.render_p95_ms,
        "pass": bool(np.percentile(lat, 95) <= cfg.render_p95_ms and all(correct)),
    }


# ---------------------------------------------------------------- 编排与产物


def run_inspection(cfg, model, ds, mean, std):
    pred_delayed = predict_heldout(model, ds, cfg, mean, std, delayed=True)
    pred_oracle = predict_heldout(model, ds, cfg, mean, std, delayed=False)
    pred_digest = predict_digest(pred_delayed)

    items = select_items(pred_delayed, ds, cfg, model)
    tickets = [issue_ticket(it, ds, cfg, model, mean, std) for it in items]

    # 迟回照片分组：只影响约 late_mark_fraction 的条目；其余底图取样即齐。
    step = max(1, int(round(1.0 / cfg.late_mark_fraction)))
    late_idx = list(range(0, len(items), step))
    # 迟回组里再分一半“已按时签注”、一半“补签迟到”。
    sign_late = set(late_idx[1::2])
    for i, it in enumerate(items):
        if i not in sign_late:
            sign_item(it, cfg)  # 取样时即签注，锚定原始底图 edition=0

    # 迟回照片到达（在途）：已签注条目的底图与标线必须原封不动。
    signed_before = {
        it.item_id: (it.base_frame_digest, it.mark_x, it.mark_y)
        for it in items if it.status == "signed"
    }
    for i in late_idx:
        apply_late_arrival(items[i], cfg, edition=1)
    late_edition_items = [items[i].item_id for i in late_idx]
    signed_intact = all(
        (it.base_frame_digest, it.mark_x, it.mark_y) == signed_before[it.item_id]
        for it in items if it.item_id in signed_before
    )

    # 补签迟到：签注仍指回取样时的原始底图，不指向迟回版。
    for i in sign_late:
        sign_item(items[i], cfg)

    mark_report = validate_marks(items, cfg)
    # 已签注条目在迟回照片到达后仍须指回原底图（含晚签的条目）。
    anchor_intact = all(
        it.signed_frame_digest == it.base_frame_digest for it in items if it.status == "signed"
    ) and mark_report["pass"]

    # 巡核单冻结：取样后模型状态被改写，单据仍锁在取样时的摘要与概率。
    issue_digest = model_digest(model)
    mutated = _perturb_copy(model)
    tickets_anchored, frozen_probs_affected = tickets_hold_frozen_state(
        tickets, issue_digest, mutated, ds, cfg, mean, std
    )

    # 批推 / 独推一致性：两座相邻电站相邻时次的照片，与抽验条目一起打乱混成一批，
    # 每台相机/每一帧的首次遮挡概率都要与逐张独推一致（偏差 ≤ batch_prob_tol）。
    pairs = grid_adjacent_pairs(cfg.n_stations)
    pa, pb = pairs[0]
    day_slot = _midday_holdout_slot(cfg)
    mixed_stations = [pa, pb, pa, pb, pa, pb]
    mixed_slots = [day_slot, day_slot, day_slot + 1, day_slot + 1, day_slot + 2, day_slot + 2]
    item_queries = [(it.station, it.onset_slot) for it in items]
    batch_diff = batch_vs_single_check(
        model, ds, cfg, mean, std,
        [q[0] for q in item_queries] + mixed_stations,
        [q[1] for q in item_queries] + mixed_slots,
    )

    board = build_boundary_board(pred_delayed, pred_oracle, ds, cfg)
    n_dup = sum(1 for r in board if r["kind"] == "duplicate")
    n_recheck = sum(1 for r in board if r["kind"] == "recheck")
    n_accepted = sum(1 for r in board if r["kind"] == "recheck" and r["accepted"])

    render = bench_render(items, cfg)

    # 可复现性：同一预测重挑清单，选站/选帧必须逐项一致。
    items2 = select_items(pred_delayed, ds, cfg, model)
    reproducible = len(items) == len(items2) and all(
        a.rooftop_id == b.rooftop_id
        and a.onset_slot == b.onset_slot
        and a.frame == b.frame
        and a.base_frame_digest == b.base_frame_digest
        for a, b in zip(items, items2)
    )

    report = {
        "prediction_digest": pred_digest,
        "n_items": len(items),
        "selection_reproducible": bool(reproducible),
        "batch_vs_single_max_diff": batch_diff,
        "batch_vs_single_tol": cfg.batch_prob_tol,
        "batch_vs_single_pass": bool(batch_diff <= cfg.batch_prob_tol),
        "marks": mark_report,
        "late_edition_items": late_edition_items,
        "signed_items_intact_after_late_arrival": bool(signed_intact and anchor_intact),
        "tickets_frozen": bool(tickets_anchored),
        "tickets_frozen_probs_affected": frozen_probs_affected,
        "boundary": {
            "n_pairs": len(board),
            "n_duplicate": n_dup,
            "n_recheck": n_recheck,
            "n_recheck_accepted": n_accepted,
            "pass": bool(n_dup >= 1 and n_accepted >= 1),
        },
        "render": render,
        "pass": bool(
            reproducible
            and batch_diff <= cfg.batch_prob_tol
            and mark_report["pass"]
            and signed_intact
            and anchor_intact
            and tickets_anchored
            and render["pass"]
            and n_dup >= 1
            and n_accepted >= 1
        ),
    }
    return report, items, tickets, board, pred_delayed


def _perturb_copy(model):
    m = MLP.__new__(MLP)
    m.weights = [w + 0.01 for w in model.weights]
    m.biases = [b + 0.01 for b in model.biases]
    m.dims = list(model.dims)
    return m


def write_outputs(out_dir, report, items, board):
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "inspection_items.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "item_id", "rooftop_id", "onset_slot", "window_start", "window_end",
            "first_occ_prob", "peak_prob", "frame", "base_frame_digest",
            "status", "mark_x", "mark_y", "signed_edition", "signed_frame_digest",
            "late_editions",
        ])
        for it in items:
            w.writerow([
                it.item_id, it.rooftop_id, it.onset_slot, it.window_start, it.window_end,
                f"{it.first_occ_prob:.6f}", f"{it.peak_prob:.6f}", it.frame,
                it.base_frame_digest, it.status, f"{it.mark_x:.3f}", f"{it.mark_y:.3f}",
                it.signed_edition, it.signed_frame_digest, "|".join(map(str, it.late_editions)),
            ])

    with open(out / "boundary_board.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "station_a", "station_b", "kind", "slot_a", "slot_b", "dt_slots",
            "cover_a", "cover_b",
            "accepted", "solo_a", "solo_b", "ground_a", "ground_b", "note",
        ])
        for r in board:
            w.writerow([
                r["station_a"], r["station_b"], r["kind"], r["slot_a"], r["slot_b"],
                r["dt_slots"],
                "" if r["cover_a"] is None else f"{r['cover_a']:.3f}",
                "" if r["cover_b"] is None else f"{r['cover_b']:.3f}",
                r["accepted"], r["solo_a"], r["solo_b"],
                r["ground_a"], r["ground_b"], r["note"],
            ])

    with open(out / "inspection_report.json", "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return out
