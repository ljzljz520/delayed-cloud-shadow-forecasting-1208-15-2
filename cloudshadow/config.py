from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    n_stations: int = 24
    days: int = 30
    holdout_days: int = 6
    slots_per_day: int = 144  # 10 分钟一个时次
    seed: int = 20261211
    n_seats: int = 3
    epochs: int = 4
    batch_size: int = 512
    lr: float = 0.02
    hidden: tuple = (48, 24)
    tol_kw: float = 0.04
    high_power_kw: float = 60.0
    throughput_target_per_min: int = 40000
    n_shading_records: int = 60
    out_dir: str = "out"
