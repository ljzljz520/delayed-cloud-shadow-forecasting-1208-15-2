import csv
from dataclasses import dataclass

import numpy as np

FIELDS = ["record_id", "rooftop_id", "day", "start_slot", "duration_slots", "depth"]


@dataclass(frozen=True)
class ShadingRecord:
    record_id: str
    rooftop_id: str
    day: int
    start_slot: int
    duration_slots: int
    depth: float


def generate_records(cfg):
    rng = np.random.default_rng(cfg.seed + 1)
    recs = []
    for i in range(cfg.n_shading_records):
        st = int(rng.integers(0, cfg.n_stations))
        recs.append(
            ShadingRecord(
                record_id=f"SH-{i:03d}",
                rooftop_id=f"RT-{st:02d}",
                day=int(rng.integers(0, cfg.days)),
                start_slot=int(rng.integers(36, 108)),  # 白天 6:00-18:00 窗口内
                duration_slots=int(rng.integers(2, 9)),
                depth=round(float(rng.uniform(0.3, 0.9)), 3),
            )
        )
    return recs


def write_csv(recs, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for r in recs:
            w.writerow([r.record_id, r.rooftop_id, r.day, r.start_slot, r.duration_slots, r.depth])


def read_csv(path):
    out = []
    with open(path) as f:
        for row in csv.DictReader(f):
            out.append(
                ShadingRecord(
                    row["record_id"],
                    row["rooftop_id"],
                    int(row["day"]),
                    int(row["start_slot"]),
                    int(row["duration_slots"]),
                    float(row["depth"]),
                )
            )
    return out
