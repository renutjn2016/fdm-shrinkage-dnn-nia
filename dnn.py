"""Deep neural network ensemble surrogate with early stopping.

Each network: 3 coded inputs -> 3 hidden layers of 64 SiLU units -> 1 linear output.
Training: full-batch AdamW (lr 5e-3, weight decay 1e-3) on the mean squared error of
the standardised response. The number of epochs is chosen by an inner leave-one-out
loop (early stopping). Eight networks with different seeds form the ensemble.
"""
import numpy as np
import torch
import torch.nn as nn

from .rsm import code

torch.set_num_threads(4)


class MLP(nn.Module):
    def __init__(self, n_in=3, width=64, depth=3):
        super().__init__()
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers.append(nn.Linear(d, 1))
        self.f = nn.Sequential(*layers)

    def forward(self, x):
        return self.f(x).squeeze(-1)


def _train(Xc, yz, seed, epochs, lr=5e-3, wd=1e-3, X_val=None, y_val=None, y_mean=0.0, y_std=1.0):
    torch.manual_seed(seed)
    net = MLP()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    xt = torch.tensor(Xc, dtype=torch.float32)
    yt = torch.tensor(yz, dtype=torch.float32)
    curve = []
    xv = torch.tensor(X_val, dtype=torch.float32) if X_val is not None else None
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((net(xt) - yt) ** 2).mean()
        loss.backward()
        opt.step()
        if xv is not None:
            with torch.no_grad():
                curve.append(float(((net(xv).numpy() * y_std + y_mean - y_val) ** 2).mean()))
    return net, np.array(curve)


class DNNEnsemble:
    def __init__(self, n_members=8, max_epochs=400, seed=0):
        self.n_members, self.max_epochs, self.seed = n_members, max_epochs, seed

    def select_epochs(self, Xc, y):
        """Inner leave-one-out loop: epoch with the lowest mean held-out error."""
        curves = []
        for j in range(len(y)):
            keep = np.arange(len(y)) != j
            _, c = _train(Xc[keep], (y[keep] - self.y_mean) / self.y_std, self.seed + 7 * j, self.max_epochs,
                          X_val=Xc[[j]], y_val=y[[j]], y_mean=self.y_mean, y_std=self.y_std)
            curves.append(c)
        return int(np.argmin(np.mean(curves, axis=0))) + 1

    def fit(self, X_actual, y, epochs=None, y_mean=None, y_std=None):
        y = np.asarray(y, float)
        Xc = code(X_actual)
        self.y_mean = y.mean() if y_mean is None else y_mean
        self.y_std = y.std() if y_std is None else y_std
        self.epochs = epochs if epochs is not None else self.select_epochs(Xc, y)
        yz = (y - self.y_mean) / self.y_std
        self.nets = [_train(Xc, yz, self.seed + 1000 + m, self.epochs)[0] for m in range(self.n_members)]
        return self

    def predict(self, X_actual, return_std=False):
        xc = torch.tensor(code(np.atleast_2d(X_actual)), dtype=torch.float32)
        with torch.no_grad():
            P = np.stack([n(xc).numpy() * self.y_std + self.y_mean for n in self.nets])
        return (P.mean(0), P.std(0)) if return_std else P.mean(0)

    def numpy_predictor(self):
        """Fast NumPy copy of the ensemble mean, used inside the optimisers."""
        W = [[(l.weight.detach().numpy().astype(float), l.bias.detach().numpy().astype(float))
              for l in n.f if isinstance(l, nn.Linear)] for n in self.nets]
        ym, ys = self.y_mean, self.y_std

        def f(X_actual):
            X = code(np.atleast_2d(X_actual))
            out = []
            for layers in W:
                h = X
                for k, (w, b) in enumerate(layers):
                    h = h @ w.T + b
                    if k < len(layers) - 1:
                        h = h / (1 + np.exp(-h))
                out.append(h[:, 0] * ys + ym)
            return np.mean(out, axis=0)
        return f


def nested_loocv(X_actual, y, n_members=8, max_epochs=400):
    """Outer leave-one-out; epochs chosen inside each training set (no leakage)."""
    X_actual, y = np.asarray(X_actual, float), np.asarray(y, float)
    mu, sd, epochs = np.empty(len(y)), np.empty(len(y)), []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        ens = DNNEnsemble(n_members, max_epochs, seed=100 * i).fit(X_actual[keep], y[keep], y_mean=y.mean(), y_std=y.std())
        m, s = ens.predict(X_actual[i], return_std=True)
        mu[i], sd[i] = m[0], s[0]
        epochs.append(ens.epochs)
    return mu, sd, epochs


def learning_curves(X_actual, y, epochs=1500, seed=0):
    """Average training and held-out MSE over leave-one-out folds without early stopping."""
    X_actual, y = np.asarray(X_actual, float), np.asarray(y, float)
    Xc, ym, ys = code(X_actual), y.mean(), y.std()
    tr_all, va_all = [], []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        torch.manual_seed(seed + i)
        net = MLP()
        opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-3)
        xt = torch.tensor(Xc[keep], dtype=torch.float32)
        yt = torch.tensor((y[keep] - ym) / ys, dtype=torch.float32)
        xv = torch.tensor(Xc[[i]], dtype=torch.float32)
        tr, va = [], []
        for ep in range(epochs):
            opt.zero_grad()
            loss = ((net(xt) - yt) ** 2).mean()
            loss.backward()
            opt.step()
            if ep % 10 == 0:
                with torch.no_grad():
                    tr.append(loss.item() * ys ** 2)
                    va.append(float(((net(xv).numpy() * ys + ym - y[i]) ** 2).mean()))
        tr_all.append(tr)
        va_all.append(va)
    return np.arange(0, epochs, 10), np.mean(tr_all, 0), np.mean(va_all, 0)
