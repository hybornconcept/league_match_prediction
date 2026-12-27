"""Base learners and the blend. Classes are always ordered (home, draw, away)."""
import numpy as np
import torch
from torch import nn
from scipy.optimize import minimize
from scipy.stats import poisson
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb


def _prep():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())


# 1. Logistic regression: simple and hard to overfit
class Logit:
    def fit(self, X, seq, y, goals):
        self.m = make_pipeline(_prep(), LogisticRegression(alpha=50, max_iter=3000)).fit(X, y)
        return self

    def predict(self, X, seq):
        return self.m.predict_proba(X)


# 2. LightGBM: non-linear interactions
class Boost:
    def fit(self, X, seq, y, goals):
        self.m = lgb.LGBMClassifier(n_estimators=250, learning_rate=.015, num_leaves=7, min_child_samples=150,
                                    subsample=.8, subsample_freq=1, colsample_bytree=.6, reg_lambda=8,
                                    random_state=0, verbose=-1, n_jobs=2, deterministic=True).fit(X, y)
        return self

    def predict(self, X, seq):
        return self.m.predict_proba(X)


# 3. Poisson goals with Dixon-Coles low-score correction
class Goals:
    """Poisson regression for each side's goals, then a Dixon-Coles corrected score grid."""
    def fit(self, X, seq, y, goals):
        self.prep = _prep().fit(X)
        Z = self.prep.transform(X)
        self.h = PoissonRegressor(alpha=.05, max_iter=1000).fit(Z, goals[:, 0])
        self.a = PoissonRegressor(alpha=.05, max_iter=1000).fit(Z, goals[:, 1])
        lh, la = self.h.predict(Z), self.a.predict(Z)
        grid = np.linspace(-.15, .1, 26)
        nll = [-np.log(np.clip(self._wdl(lh, la, rho)[np.arange(len(y)), y], 1e-9, 1)).sum() for rho in grid]
        self.rho = float(grid[int(np.argmin(nll))])
        return self

    @staticmethod
    def _wdl(lh, la, rho):
        k = np.arange(11)
        M = poisson.pmf(k, lh[:, None])[:, :, None] * poisson.pmf(k, la[:, None])[:, None, :]
        M[:, 0, 0] *= 1 - lh * la * rho; M[:, 0, 1] *= 1 + lh * rho
        M[:, 1, 0] *= 1 + la * rho;      M[:, 1, 1] *= 1 - rho
        P = np.stack([np.tril(M, -1).sum((1, 2)), np.trace(M, axis1=1, axis2=2), np.triu(M, 1).sum((1, 2))], 1)
        return P / P.sum(1, keepdims=True)

    def predict(self, X, seq):
        Z = self.prep.transform(X)
        return self._wdl(self.h.predict(Z), self.a.predict(Z), self.rho)


# 4. Deep learning: GRU over each team's last 10 matches + MLP
class _Net(nn.Module):
    """A shared GRU reads each team's last matches; an MLP mixes that with the table features."""
    def __init__(self, n_feat, seq_dim, n_out=3):
        super().__init__()
        self.gru = nn.GRU(seq_dim, 12, batch_first=True)
        self.drop = nn.Dropout(.35)
        self.head = nn.Sequential(nn.Linear(n_feat + 24, 32), nn.GELU(), nn.Dropout(.35), nn.Linear(32, n_out))
        self.skip = nn.Linear(n_feat, n_out)

    def forward(self, x, s):
        _, h = self.gru(s[:, 0]); _, a = self.gru(s[:, 1])
        return self.skip(x) + self.head(torch.cat([x, self.drop(h[0]), self.drop(a[0])], 1))


class Deep:
    def __init__(self, seeds=3, epochs=14):
        self.seeds, self.epochs = seeds, epochs

    def fit(self, X, seq, y, goals):
        torch.set_num_threads(2)
        self.prep = _prep().fit(X)
        x = torch.tensor(self.prep.transform(X), dtype=torch.float32)
        s, t = torch.tensor(seq), torch.tensor(y, dtype=torch.long)
        self.nets = []
        for seed in range(self.seeds):
            torch.manual_seed(seed)
            net = _Net(x.shape[1], s.shape[-1])
            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=.08)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=self.epochs * (len(y) // 256 + 1))
            for _ in range(self.epochs):
                for b in torch.randperm(len(y)).split(256):
                    opt.zero_grad()
                    nn.functional.cross_entropy(net(x[b], s[b]), t[b]).backward()
                    opt.step()
                    if sched.last_epoch < sched.total_steps - 1:
                        sched.step()
            self.nets.append(net.eval())
        return self

    def predict(self, X, seq):
        x = torch.tensor(self.prep.transform(X), dtype=torch.float32)
        with torch.no_grad():
            return np.mean([net(x, torch.tensor(seq)).softmax(1).numpy() for net in self.nets], 0)


# Blend: weighted average with temperature calibration
MODELS = {"logistic": Logit, "boosting": Boost, "goals": Goals, "deep": Deep}


def blend(probs, w):
    """w = one weight per model plus a final temperature."""
    P = sum(wi * p for wi, p in zip(w[:-1], probs))
    P = np.clip(P, 1e-9, 1) ** (1 / w[-1])
    return P / P.sum(1, keepdims=True)


def fit_blend(probs, y):
    n = len(probs)

    def loss(w):
        return -np.log(blend(probs, w)[np.arange(len(y)), y]).mean()

    res = minimize(loss, np.r_[np.full(n, 1 / n), 1.0], method="SLSQP",
                   bounds=[(0, 1)] * n + [(.7, 1.4)],
                   constraints={"type": "eq", "fun": lambda w: w[:-1].sum() - 1})
    return res.x
