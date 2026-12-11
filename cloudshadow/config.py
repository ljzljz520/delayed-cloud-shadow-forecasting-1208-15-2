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

    # 云图标注抽验：首次遮挡检测与抽验清单
    inspection_top_k: int = 36
    max_items_per_station: int = 2
    review_half_slots: int = 3  # 云缘掠过屋顶的复核窗口半宽（时次）
    first_occ_lo: float = 0.15
    first_occ_hi: float = 0.45
    onset_smooth_window: int = 3  # 10 分钟时次，3 个即 30 分钟平滑
    onset_min_sep_slots: int = 12
    day_start_hour: float = 6.0
    day_end_hour: float = 19.0

    # 推理/图像绑定：批推与逐帧独推的首次遮挡概率容差
    batch_prob_tol: float = 0.0003

    # 手工标线校验
    n_manual_marks: int = 36
    mark_tol_px: float = 2.0
    late_mark_fraction: float = 0.2

    # 归属边界抽验榜：重复标注 vs 真实需补核
    boundary_dup_window_slots: int = 1
    boundary_move_min_slots: int = 3
    boundary_move_max_slots: int = 12
    same_cloud_cover_tol: float = 0.15
    solo_tol_slots: int = 3
    ground_tol_slots: int = 6

    # 底图渲染性能：2 核并发切 50 个场景，P95 时限
    render_workers: int = 2
    render_scenarios: int = 50
    render_p95_ms: float = 130.0
    render_size: int = 128
