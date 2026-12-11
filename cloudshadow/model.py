import numpy as np


class MLP:
    def __init__(self, dims, rng):
        self.dims = list(dims)
        self.weights = []
        self.biases = []
        for fi, fo in zip(self.dims[:-1], self.dims[1:]):
            self.weights.append(rng.standard_normal((fi, fo)) * np.sqrt(2.0 / fi))
            self.biases.append(np.zeros(fo))

    def forward(self, X):
        acts = [X]
        pre = []
        A = X
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            Z = A @ w + b
            pre.append(Z)
            A = Z if i == last else np.maximum(Z, 0.0)
            acts.append(A)
        return A, acts, pre

    def predict(self, X):
        return self.forward(X)[0]

    def backward(self, acts, pre, y):
        n = y.shape[0]
        dA = 2.0 * (acts[-1] - y) / n
        L = len(self.weights)
        gw = [None] * L
        gb = [None] * L
        for i in range(L - 1, -1, -1):
            dZ = dA if i == L - 1 else dA * (pre[i] > 0.0)
            gw[i] = acts[i].T @ dZ
            gb[i] = dZ.sum(axis=0)
            dA = dZ @ self.weights[i].T
        return gw, gb

    def save(self, path):
        arrays = {}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f"w{i}"] = w
            arrays[f"b{i}"] = b
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        n = len(z.files) // 2
        m = cls.__new__(cls)
        m.weights = [z[f"w{i}"].copy() for i in range(n)]
        m.biases = [z[f"b{i}"].copy() for i in range(n)]
        m.dims = [m.weights[0].shape[0]] + [w.shape[1] for w in m.weights]
        return m


def max_param_diff(a, b):
    d = 0.0
    for wa, wb in zip(a.weights, b.weights):
        d = max(d, float(np.max(np.abs(wa - wb))))
    for ba, bb in zip(a.biases, b.biases):
        d = max(d, float(np.max(np.abs(ba - bb))))
    return d
