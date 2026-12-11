import numpy as np


def _sgd_step(model, gw, gb, lr):
    for i in range(len(model.weights)):
        model.weights[i] -= lr * gw[i]
        model.biases[i] -= lr * gb[i]


def train_single(model, X, y, perms, cfg):
    n = len(X)
    losses = []
    for ep in range(cfg.epochs):
        perm = perms[ep]
        tot = 0.0
        for s in range(0, n, cfg.batch_size):
            idx = perm[s : s + cfg.batch_size]
            xb, yb = X[idx], y[idx]
            pred, acts, pre = model.forward(xb)
            tot += float(np.mean((pred - yb) ** 2)) * len(idx)
            gw, gb = model.backward(acts, pre, yb)
            _sgd_step(model, gw, gb, cfg.lr)
        losses.append(tot / n)
    return losses


def train_three(model, X, y, perms, cfg):
    # 三席分训：每个批次切成 3 个分片，各席独立算梯度，按分片样本数加权平均后统一更新。
    # 与单席整批梯度在数学上等价，仅存在浮点求和次序差异。
    n = len(X)
    losses = []
    for ep in range(cfg.epochs):
        perm = perms[ep]
        tot = 0.0
        for s in range(0, n, cfg.batch_size):
            idx = perm[s : s + cfg.batch_size]
            shards = np.array_split(idx, cfg.n_seats)
            gw_sum = [np.zeros_like(w) for w in model.weights]
            gb_sum = [np.zeros_like(b) for b in model.biases]
            tot_n = 0
            for shard in shards:
                if len(shard) == 0:
                    continue
                xb, yb = X[shard], y[shard]
                pred, acts, pre = model.forward(xb)
                tot += float(np.mean((pred - yb) ** 2)) * len(shard)
                gw, gb = model.backward(acts, pre, yb)
                for i in range(len(gw)):
                    gw_sum[i] += gw[i] * len(shard)
                    gb_sum[i] += gb[i] * len(shard)
                tot_n += len(shard)
            _sgd_step(model, [g / tot_n for g in gw_sum], [g / tot_n for g in gb_sum], cfg.lr)
        losses.append(tot / n)
    return losses
