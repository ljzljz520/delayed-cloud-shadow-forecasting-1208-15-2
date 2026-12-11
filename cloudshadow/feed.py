from collections import namedtuple

import numpy as np

Event = namedtuple("Event", ["arrival", "station", "slot", "cover", "odepth"])


def build_events(ds, cfg, slots, delayed, seed):
    # 每张云图基础延迟 0~4 个时次；验证模式下高功率电站额外拖 3~9 个时次。
    rng = np.random.default_rng(seed)
    S = cfg.n_stations
    n = len(slots)
    delay = rng.integers(0, 5, size=(S, n))
    if delayed:
        high = ds["cap"] >= cfg.high_power_kw
        delay[high, :] += rng.integers(3, 10, size=(int(high.sum()), n))
    events = []
    for j, t in enumerate(slots):
        for s in range(S):
            events.append(Event(int(t) + int(delay[s, j]), s, int(t), ds["cover"][s, t], ds["odepth"][s, t]))
    events.sort(key=lambda e: (e.arrival, e.station, e.slot))
    return events


class StaleFeed:
    # 按到达顺序消费云图；同一电站乱序到达时只保留时次最新的一张。
    def __init__(self, events, n_stations):
        self.events = events
        self.ptr = 0
        self.cover = np.zeros(n_stations)
        self.odepth = np.zeros(n_stations)
        self.have = np.zeros(n_stations, dtype=bool)
        self.latest_slot = np.full(n_stations, -1)

    def advance(self, t):
        ev = self.events
        while self.ptr < len(ev) and ev[self.ptr].arrival <= t:
            e = ev[self.ptr]
            self.ptr += 1
            if e.slot > self.latest_slot[e.station]:
                self.latest_slot[e.station] = e.slot
                self.cover[e.station] = e.cover
                self.odepth[e.station] = e.odepth
                self.have[e.station] = True

    def current(self):
        return (
            np.where(self.have, self.cover, 0.0),
            np.where(self.have, self.odepth, 0.0),
        )
