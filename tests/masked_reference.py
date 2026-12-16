"""Reference implementations used by the tests only.

``masked_logits`` evaluates independently masked members of an FLMNet tower: a mask $u_l$ on
the gate units $r_l$ and a mask $v_l$ on the layer output $x_l$, each coordinate kept with
probability $1-\\rho$ and inverted-scaled (Section 4). Neither mask reaches the gate input, so
the mean over masks is the clean forward pass and the variance is the closed form $\\hat V$.
``exact_variance`` evaluates Theorem 4.2 densely ($O(h^2)$ per row) in NumPy.
"""
import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def masked_logits(tower, xall, rho, gen):
    """One masked member per row of ``xall`` (call with the tower in evaluation mode)."""
    B, h, C, d, k = int(xall.shape[0]), tower.h, tower.C, tower.d, tower.k
    keep = 1.0 - float(rho)
    dt = xall.dtype
    xp = tower._x0p(xall)
    fs = tower._fg_layer_factors(xall)
    x0c = xp.view(B, C, d)
    x = xp
    for li in range(tower.L):
        r = F.relu(tower._gate_body(li, x0c))
        u = (torch.rand(B, C, k, generator=gen, dtype=dt) >= rho).to(dt) / keep
        g = tower._mix(li, (u * r).reshape(B, C * k))
        e1 = 1.0 + g
        if fs[li] is not None:
            e1 = e1 * fs[li]
        v = (torch.rand(B, h, generator=gen, dtype=dt) >= rho).to(dt) / keep
        x = v * x * e1
    return tower._readout(x)


@torch.no_grad()
def cf_terms(tower, xall, rho):
    """Clean-chain quantities and the closed form: ``(z, a, r_l, E1_l, F_l, V, V_diag, V_off)``."""
    xp = tower._x0p(xall)
    fs = tower._fg_layer_factors(xall)
    z, _xL, _gs, e1s, rs = tower._clean_chain(xp, fs, want_r=True)
    a = tower._a_vec(xp)
    V, Vd, Vo = tower.closed_form_V(a, rs, e1s, fs, rho=rho)
    return z, a, rs, e1s, fs, V, Vd, Vo


def _K_dense(tower, rs, fs, li, b):
    U = tower.U[li].detach().numpy()
    r2 = (rs[li][b].reshape(-1) ** 2).detach().numpy()
    K = U @ np.diag(r2) @ U.T
    if fs[li] is not None:
        f = fs[li][b].detach().numpy()
        K = K * np.outer(f, f)
    return K


def exact_variance(tower, a, rs, e1s, fs, rho):
    """Var_m[z_m] from Theorem 4.2: sum_jj' a_j a_j' (prod_l Q_l - prod_l E1_l E1_l')."""
    w = rho / (1.0 - rho)
    an = a.detach().numpy()
    B, h = an.shape
    out = np.empty(B)
    for b in range(B):
        ab = an[b]
        Mq = np.outer(ab, ab)
        Mm = np.outer(ab, ab)
        for li in range(tower.L):
            E1 = e1s[li][b].detach().numpy()
            K = _K_dense(tower, rs, fs, li, b)
            Mq = Mq * ((1.0 + w * np.eye(h)) * (np.outer(E1, E1) + w * K))
            Mm = Mm * np.outer(E1, E1)
        out[b] = Mq.sum() - Mm.sum()
    return out


def cross_layer_second_order(tower, a, rs, e1s, fs, rho):
    """The omega^2 cross-layer off-diagonal term that the cheap form leaves out."""
    w = rho / (1.0 - rho)
    an = a.detach().numpy()
    B, _h = an.shape
    out = np.zeros(B)
    for b in range(B):
        ab = an[b]
        E1 = [e1s[li][b].detach().numpy() for li in range(tower.L)]
        Ks = [_K_dense(tower, rs, fs, li, b) for li in range(tower.L)]
        P = np.prod(np.array(E1), axis=0)
        for li in range(tower.L):
            for lp in range(li + 1, tower.L):
                Pm = P / (E1[li] * E1[lp])
                M2 = np.outer(ab * Pm, ab * Pm) * Ks[li] * Ks[lp]
                out[b] += w * w * (M2.sum() - np.trace(M2))
    return out


@torch.no_grad()
def perturb(tower, seed=20260910, scale=0.3):
    """Move every bias and the recalibration gains away from their zero initialization."""
    g = torch.Generator().manual_seed(seed)
    for p in list(tower.b) + list(tower.c) + [tower.beta_fg, tower.head.bias]:
        p.add_(scale * torch.randn(p.shape, generator=g, dtype=p.dtype))
    return tower
