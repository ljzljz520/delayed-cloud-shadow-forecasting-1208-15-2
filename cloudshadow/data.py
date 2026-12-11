import numpy as np

FEATURES = [
    "clearsky",
    "hour_sin",
    "hour_cos",
    "cover",
    "odepth",
    "shade",
    "temp",
    "humidity",
    "capacity",
    "azim_sin",
    "azim_cos",
]


def train_end_slot(cfg):
    return (cfg.days - cfg.holdout_days) * cfg.slots_per_day


def generate_dataset(cfg, records):
    rng = np.random.default_rng(cfg.seed)
    S, T = cfg.n_stations, cfg.days * cfg.slots_per_day

    cap = np.concatenate([rng.uniform(5.0, 30.0, S - 8), rng.uniform(60.0, 120.0, 8)])
    rng.shuffle(cap)
    azim = rng.uniform(-np.pi, np.pi, S)

    cover = np.zeros((S, T))
    x = rng.uniform(0.0, 0.4, S)
    innov = rng.uniform(0.0, 1.0, (S, T))
    noise = rng.normal(0.0, 0.05, (S, T))
    for t in range(T):
        x = 0.92 * x + 0.08 * innov[:, t] + noise[:, t]
        np.clip(x, 0.0, 1.0, out=x)
        cover[:, t] = x
    odepth = cover * rng.uniform(2.0, 8.0, (S, T))

    slots = np.arange(T)
    hour = (slots % cfg.slots_per_day) * 24.0 / cfg.slots_per_day
    dayfrac = np.clip((hour - 6.0) / 12.0, 0.0, 1.0)
    clearsky = np.sin(np.pi * dayfrac) ** 1.3

    temp = 12.0 + 9.0 * np.sin(np.pi * dayfrac)[None, :] + rng.normal(0.0, 1.5, (S, T))
    hum = rng.uniform(0.3, 0.9, (S, T))

    shade = np.zeros((S, T))
    for rec in records:
        st = int(rec.rooftop_id.split("-")[1])
        g0 = rec.day * cfg.slots_per_day + rec.start_slot
        shade[st, g0 : g0 + rec.duration_slots] = rec.depth

    p_unit = clearsky[None, :] * (1.0 - 0.85 * cover) * (1.0 - shade) * (1.0 - 0.004 * (temp - 25.0))
    p_unit += rng.normal(0.0, 0.008, (S, T))
    np.clip(p_unit, 0.0, 1.0, out=p_unit)
    power_kw = p_unit * cap[:, None]

    return {
        "cap": cap,
        "azim": azim,
        "cover": cover,
        "odepth": odepth,
        "clearsky": clearsky,
        "temp": temp,
        "hum": hum,
        "shade": shade,
        "p_unit": p_unit,
        "power_kw": power_kw,
    }


def build_features(ds, cfg, st, sl, cover=None, odepth=None):
    hour = (sl % cfg.slots_per_day) * 24.0 / cfg.slots_per_day
    cov = ds["cover"][st, sl] if cover is None else cover
    odp = ds["odepth"][st, sl] if odepth is None else odepth
    return np.column_stack(
        [
            ds["clearsky"][sl],
            np.sin(2.0 * np.pi * hour / 24.0),
            np.cos(2.0 * np.pi * hour / 24.0),
            cov,
            odp,
            ds["shade"][st, sl],
            ds["temp"][st, sl],
            ds["hum"][st, sl],
            ds["cap"][st],
            np.sin(ds["azim"][st]),
            np.cos(ds["azim"][st]),
        ]
    )


def build_train_xy(ds, cfg):
    t0 = train_end_slot(cfg)
    S = cfg.n_stations
    st = np.repeat(np.arange(S), t0)
    sl = np.tile(np.arange(t0), S)
    X = build_features(ds, cfg, st, sl)
    y = ds["p_unit"][st, sl].reshape(-1, 1)
    return X, y


def feature_stats(X):
    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 1e-8)
    return mean, std


def save_dataset(ds, path, feat_mean, feat_std):
    np.savez(path, feat_mean=feat_mean, feat_std=feat_std, **ds)


def load_dataset(path):
    z = np.load(path)
    ds = {k: z[k] for k in z.files}
    mean = ds.pop("feat_mean")
    std = ds.pop("feat_std")
    return ds, mean, std
