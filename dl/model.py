"""Transformer forecaster of next month's cases per locality, with a hurdle negative binomial output.

Input for predicting month t at locality i: a sequence of L + 1 monthly tokens, months t-L ... t.
  history tokens (t-L ... t-1): that month's covariates + log(1 + cases)
  target token   (t):           month t's covariates (all lagged or annual, so known) + a "target" flag, no cases
plus learned embeddings for calendar month, position in the window, state and the locality itself.

Representation: the encoder's output at the target token (what the history says about month t),
joined to the locality embedding (what is persistent about the place, the role of INLA's locality effect).
`representation()` returns it, for maps or clustering of localities.

Output: the same family as the INLA fit (zeroinflatednbinomial0, a hurdle): P(0) = p0, and positive
counts follow a zero-truncated NB(mu, size). Unlike the INLA fit, p0 is predicted per locality-month;
size is one shared parameter, as in INLA.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Forecaster(nn.Module):
    def __init__(self, n_feat, n_loc, n_state, window=24, d=64, heads=4, layers=3, loc_dim=16, dropout=0.1):
        super().__init__()
        self.window = window
        self.inp = nn.Linear(n_feat + 2, d)                         # covariates, log1p(cases), target flag
        self.pos = nn.Parameter(torch.randn(window + 1, d) * 0.02)
        self.moy = nn.Embedding(12, d)
        self.state = nn.Embedding(n_state, d)
        self.loc = nn.Embedding(n_loc, loc_dim)
        nn.init.normal_(self.loc.weight, std=0.01)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=4 * d, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d + loc_dim, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 2))
        self.log_size = nn.Parameter(torch.zeros(()))
        self.register_buffer("target_flag", torch.cat([torch.zeros(window), torch.ones(1)]))

    def representation(self, x, logc, moy, state, loc):
        """x [B, L+1, F] covariates, logc [B, L+1] log1p cases (last = 0), moy [B, L+1] 0-11, state/loc [B]."""
        flag = self.target_flag.expand(x.shape[0], -1)
        tok = torch.cat([x, logc.unsqueeze(-1), flag.unsqueeze(-1)], -1)
        h = self.inp(tok) + self.pos + self.moy(moy) + self.state(state).unsqueeze(1)
        h = self.norm(self.encoder(h)[:, -1])
        return torch.cat([h, self.loc(loc)], -1)

    def forward(self, x, logc, moy, state, loc):
        out = self.head(self.representation(x, logc, moy, state, loc))
        return out[:, 0].clamp(-15, 10), out[:, 1]                  # log mu, logit p0


def _log1mexp(x):
    """log(1 - exp(x)) for x < 0, stable at both ends."""
    return torch.where(x > -0.6931, torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


def hurdle_nll(y, log_mu, logit_p0, log_size, reduction="mean"):
    """Negative log-likelihood of the hurdle NB (INLA zeroinflatednbinomial0): mean, or per row with reduction="none"."""
    s, mu = log_size.exp(), log_mu.exp()
    log_nb0 = -s * torch.log1p(mu / s)                                  # log NB(0 | mu, s)
    log_nb = (torch.lgamma(y + s) - torch.lgamma(s) - torch.lgamma(y + 1)
              + log_nb0 + y * (log_mu - torch.log(s + mu)))
    pos = F.logsigmoid(-logit_p0) + log_nb - _log1mexp(log_nb0.clamp(max=-1e-7))
    ll = torch.where(y == 0, F.logsigmoid(logit_p0), pos)
    return -ll if reduction == "none" else -ll.mean()


def hurdle_mean(log_mu, logit_p0, log_size):
    s, mu = log_size.exp(), log_mu.exp()
    return torch.sigmoid(-logit_p0) * mu / -torch.expm1(-s * torch.log1p(mu / s))
