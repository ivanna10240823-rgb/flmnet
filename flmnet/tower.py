r"""The FLMNet tower and the closed-form penalty.

Tower (Section 4, Eq. (17)). With $h = Cd$ and $k = hM/C$ gate units per field, the chain starts
from the recalibrated embedding $x_0' = x_0 \odot F_0(x_0)$ and, for $l = 1, \dots, L$,

    r_{l,f} = relu(A_{l,f} x'_{0,f} + b_{l,f})      field-local gate units (C blocks of k units)
    g_l     = U_l r_l + c_l                          mixer back to width h
    x_l     = x_{l-1} * F_l * (1 + g_l)              multiplicative carrier update
    z       = <w, x_L> + b_0                         linear readout

where $F_l$ are the field recalibration factors (one $C\times C$ table per coordinate group,
applied at the inputs of the first $D^{fg}$ layers, each reading the original embedding; the
factor at the input of layer $l+1$ is folded into layer $l$). The gates read $x_0$ only, so the
clean forward pass is the mean logit over masks (Proposition 4.1).

Closed-form penalty (Section 3.3 and Section 4). With masks on the gate units ($u_l$) and on the
layer outputs ($v_l$), each kept with probability $1-\rho$ and inverted-scaled, plus optional
backbone field masking at rate $\rho_f$, the variance surrogate of the masked logit is
$\hat V_{\mathrm{total}} = V_{\mathrm{diag}} + V_{\mathrm{off}} + V_{\mathrm{fdrop}}$
(Eqs. (22)-(24)); the trained penalty is the three-point Gauss-Hermite estimate of the softplus
Jensen gap $A(z, \hat V_{\mathrm{total}})$ (Eq. (12)).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data as _dataset
from .config import RHO, dataset_d_choices
from .variant import (
    L_SEARCH,
    M_SEARCH,
    GateSpec,
    assert_fgate_axes,
    expected_params_flocal,
    field_local_k,
    field_local_shapes,
    flocal_flops_per_sample,
)

#: Number of Gauss-Hermite nodes in the surrogate of the softplus gap.
GH_N = 3


def _gauss_hermite_probabilists(n):
    """Nodes and weights of the probabilists' Gauss-Hermite rule, normalised to sum to one."""
    import numpy as np
    xi, lam = np.polynomial.hermite_e.hermegauss(int(n))
    return [float(v) for v in xi], [float(v) / math.sqrt(2.0 * math.pi) for v in lam]


GH_XI, GH_LAM = _gauss_hermite_probabilists(GH_N)
# The three-point rule must be (0, +-sqrt(3)) with weights (2/3, 1/6, 1/6).
for _xi, _lam in zip(GH_XI, GH_LAM):
    _xi_want = 0.0 if abs(_xi) < 1e-12 else math.copysign(math.sqrt(3.0), _xi)
    _lam_want = 2.0 / 3.0 if abs(_xi) < 1e-12 else 1.0 / 6.0
    if abs(_xi - _xi_want) > 1e-12 or abs(_lam - _lam_want) > 1e-12:
        raise AssertionError(f"Gauss-Hermite rule with n={GH_N} gave xi={GH_XI}, lambda={GH_LAM}; "
                             f"expected (0, +-sqrt(3)) and (2/3, 1/6, 1/6)")
if abs(sum(GH_LAM) - 1.0) > 1e-12 or abs(sum(l * x * x for x, l in zip(GH_XI, GH_LAM)) - 1.0) > 1e-12:
    raise AssertionError("Gauss-Hermite weights must satisfy sum(lambda) = sum(lambda xi^2) = 1")

#: Variances at or below this value are treated as zero in the square root.
_CF_V_TINY = 1e-20


def _safe_sqrt(v):
    """sqrt(v) for v > _CF_V_TINY and 0 otherwise, with a finite gradient everywhere."""
    pos = v > _CF_V_TINY
    return torch.where(pos, torch.where(pos, v, torch.ones_like(v)).sqrt(), torch.zeros_like(v))


def gh_softplus_gap(z, V):
    r"""Gaussian surrogate of the softplus gap (Eq. (12)):
    $A(z, V) = \sum_i \lambda_i [\mathrm{softplus}(z + \xi_i \sqrt V) - \mathrm{softplus}(z)]$."""
    sd = _safe_sqrt(V)
    base = F.softplus(z)
    out = None
    for xi, lam in zip(GH_XI, GH_LAM):
        if xi == 0.0:
            continue
        t = lam * (F.softplus(z + xi * sd) - base)
        out = t if out is None else out + t
    return out


def h_from_Cd(C, d):
    """Tower width $h = Cd$."""
    return int(C) * int(d)


# ----------------------------------------------------------------------------- initialization
def _act_moments(s, n=4001, mu=0.0):
    """First two moments of relu(x) for x ~ N(mu, s^2), by numerical integration."""
    import numpy as np
    if s <= 0:
        return 0.0, 0.0
    mu = float(mu)
    x = np.linspace(mu - 8.0 * s, mu + 8.0 * s, int(n))
    pdf = np.exp(-0.5 * ((x - mu) / s) ** 2) / (s * math.sqrt(2.0 * math.pi))
    y = np.maximum(x, 0.0)
    dx = x[1] - x[0]
    return float((y * pdf).sum() * dx), float((y * y * pdf).sum() * dx)


def _xavier_var(fan_in, fan_out):
    """Variance of Xavier-normal initialization."""
    return 2.0 / (float(fan_in) + float(fan_out))


def factory_q0(world, C, d, emb_init_std):
    """Mean squared norm per field of the embedding at initialization, $q_0$.

    Categorical fields contribute $d\\,\\sigma_{emb}^2$; numeric fields contribute
    $d\\,E[x^2]\\,\\mathrm{Var}(w)$ with the dataset constant ``data.NUMERIC_EX2``."""
    d, C, world = int(d), int(C), str(world)
    _wantC = _dataset.CSV_DATASETS.get(world)
    if _wantC is not None and int(_wantC) != C:
        raise AssertionError(f"dataset {world!r} has C={int(_wantC)} in data.CSV_DATASETS, got C={C}")
    n_num = int(_dataset.NUMERIC_HEAD.get(world, 0))
    if n_num <= 0:
        return float(d) * float(emb_init_std) ** 2
    q_cat = float(C - n_num) * float(d) * float(emb_init_std) ** 2
    ex2 = _dataset.NUMERIC_EX2.get(world)
    if ex2 is None:
        raise AssertionError(f"dataset {world!r} has {n_num} numeric fields but no E[x^2] entry in "
                             f"data.NUMERIC_EX2; measure mean(x^2) of those columns on the train split")
    var_w = 2.0 / (1.0 + float(d))
    q_num = float(n_num) * float(d) * float(ex2) * var_w
    return (q_num + q_cat) / float(C)


def _step0_chain_q(L, M, d, C, q0=1.0):
    """Predicted mean square of the carrier after L layers at initialization."""
    C, d, L, M = int(C), int(d), int(L), int(M)
    h = h_from_Cd(C, d)
    k = field_local_k(C, h, M)
    q0g = float(q0)
    v_in = q0g / float(d)
    s2 = d * v_in * _xavier_var(d, k)
    _m1, m2 = _act_moments(math.sqrt(max(s2, 0.0)), mu=0.0)
    var_g = C * k * _xavier_var(C * k, h) * m2
    return float(q0) * (1.0 + var_g) ** L


def analytic_step0_std_z(L, M, d, C, q0=1.0):
    """Predicted standard deviation of the logit at initialization."""
    h = h_from_Cd(C, d)
    qL = _step0_chain_q(L, M, d, C, q0)
    return math.sqrt(h * (qL / float(d)) * _xavier_var(h, 1))


def analytic_step0_chain_ratio(L, M, d, C, q0=1.0):
    """Predicted ratio std(x_L) / std(x_0) at initialization."""
    return math.sqrt(_step0_chain_q(L, M, d, C, q0) / float(q0))


def validate_spec(cfg, C=None):
    """Check the model factors against the dataset; returns ``(L, M, kappa, rho, spec)``."""
    L, M, k = int(cfg.L), int(cfg.M), float(cfg.kappa)
    spec = GateSpec.parse(str(getattr(cfg, "variant", "") or ""))
    if L not in L_SEARCH or M not in M_SEARCH:
        raise ValueError(f"L must be in {L_SEARCH} and M in {M_SEARCH}, got L={L} M={M}")
    if k < 0:
        raise ValueError(f"kappa must be >= 0, got {k}")
    _w = str(getattr(cfg, "world", ""))
    want_C = _dataset.CSV_DATASETS.get(_w)
    want_d = dataset_d_choices(_w)
    if want_C is None:
        raise ValueError(f"dataset {_w!r} is not registered in datasets.CSV_DATASETS")
    if int(cfg.C) != int(want_C) or int(cfg.d) not in want_d:
        raise ValueError(f"dataset {_w} needs C={want_C} and d in {want_d}, got C={cfg.C} d={cfg.d}")
    if not bool(getattr(cfg, "blind_test", False)):
        raise ValueError("training runs with blind_test=True (test.csv is never read)")
    if int(getattr(cfg, "n_hold", 0)):
        raise ValueError("n_hold must be 0 (the full training split is used)")
    return L, M, k, float(getattr(cfg, "rho", RHO)), spec


# ----------------------------------------------------------------------------- tower
class FieldLocalTower(nn.Module):
    """The FLMNet tower (field-local gates, mixer, recalibration, multiplicative chain)."""

    def __init__(self, device, *, C, d, L, M, spec=None):
        super().__init__()
        spec = (spec if isinstance(spec, GateSpec) else GateSpec.parse(spec or "")).check()
        self.C, self.d, self.L, self.M = int(C), int(d), int(L), int(M)
        if self.L < 1:
            raise ValueError(f"L must be >= 1, got {self.L}")
        if self.M < 1:
            raise ValueError(f"M must be >= 1, got {self.M}")
        self.h = h_from_Cd(self.C, self.d)
        h, Cc, dd = self.h, self.C, self.d
        # The random number stream is consumed in a fixed order so that a given seed reproduces
        # the released models: L dense gates of the QNN backbone are drawn and discarded before
        # the readout is created (they are not part of FLMNet).
        for _ in range(self.L):
            nn.Linear(h, self.M * h)
        self.head = nn.Linear(h, 1)
        self.head.to(device)
        self.spec = spec
        self.k = field_local_k(Cc, h, self.M)
        k = self.k
        self.fgroups = int(spec.fgroups)
        self.fdepth = int(spec.fdepth)
        assert_fgate_axes(Cc, dd, self.L, self.fgroups, self.fdepth)
        field_local_shapes(self.L, self.M, Cc, dd, self.fgroups, self.fdepth)
        self.A = nn.ParameterList([nn.Parameter(torch.empty(Cc, k, dd)) for _ in range(self.L)])
        self.b = nn.ParameterList([nn.Parameter(torch.empty(Cc, k)) for _ in range(self.L)])
        self.U = nn.ParameterList([nn.Parameter(torch.empty(h, Cc * k)) for _ in range(self.L)])
        self.c = nn.ParameterList([nn.Parameter(torch.empty(h)) for _ in range(self.L)])
        for li in range(self.L):
            for f in range(Cc):
                nn.init.xavier_normal_(self.A[li][f])
            nn.init.zeros_(self.b[li])
            nn.init.xavier_normal_(self.U[li])
            nn.init.zeros_(self.c[li])
        nn.init.xavier_normal_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        _H, _D = self.fgroups, self.fdepth
        # Recalibration: W^fg[i, a] is the C x C table of application i and coordinate group a;
        # beta^fg starts at zero, so every recalibration starts as the identity.
        self.Wfg = nn.Parameter(torch.empty(_D, _H, Cc, Cc))
        self.beta_fg = nn.Parameter(torch.zeros(_D, Cc))
        _Wv = self.Wfg.view(_D, _H, Cc, Cc)
        for _di in range(_D):
            for _ai in range(_H):
                nn.init.xavier_normal_(_Wv[_di][_ai])
        # Training-time statistics (not part of the state dict; reported only).
        self.register_buffer("_g_neg", torch.zeros(self.L, dtype=torch.long), persistent=False)
        self.register_buffer("_g_tot", torch.zeros(self.L, dtype=torch.long), persistent=False)
        self.register_buffer("_g_min", torch.full((self.L,), float("inf")), persistent=False)
        self.register_buffer("_g_q", torch.full((self.L, 2), float("nan")), persistent=False)
        self.register_buffer("_z_alive", torch.zeros(self.L, self.C, self.k, dtype=torch.bool),
                             persistent=False)
        self.register_buffer("_z_pos_sum", torch.zeros(self.L), persistent=False)
        self.register_buffer("_z_pos_n", torch.zeros(self.L, dtype=torch.long), persistent=False)
        self.register_buffer("_cf_v_sum", torch.zeros(()), persistent=False)
        self.register_buffer("_cf_a_sum", torch.zeros(()), persistent=False)
        self.register_buffer("_cf_d_sum", torch.zeros(()), persistent=False)
        self.register_buffer("_cf_o_sum", torch.zeros(()), persistent=False)
        self.register_buffer("_cf_n", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("_cf_neg", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("_cf_rows", torch.zeros((), dtype=torch.long), persistent=False)
        self._field_capture = False
        self.to(device)

    # ------------------------------------------------------------------ recalibration
    def _x0p(self, xall):
        """Recalibrated embedding $x_0' = x_0 \\odot F_0(x_0)$."""
        B = int(xall.shape[0])
        x0c = xall.view(B, self.C, self.d)
        return (x0c * self._fg_scale(xall, 0)).reshape(B, self.h)

    def _fg_scale(self, xall, i):
        """Recalibration factor of application i: $1 + \\beta_i \\odot (W_i x_0)$, where each
        coordinate group of the embedding has its own field-mixing table."""
        B, C, d, Hf = int(xall.shape[0]), self.C, self.d, self.fgroups
        x0c = xall.view(B, C, d)
        W = self.Wfg.view(self.fdepth, Hf, C, C)[i]
        beta = self.beta_fg.view(self.fdepth, C)[i].view(1, C, 1)
        dh = d // Hf
        xg = x0c.view(B, C, Hf, dh)
        gates = torch.stack([torch.einsum("bcq,fc->bfq", xg[:, :, a, :], W[a]) for a in range(Hf)],
                            dim=2).reshape(B, C, d)
        return 1.0 + beta * gates

    def _fg_layer_factors(self, xall):
        """Per-layer factors $F_l$: application i (i >= 1) multiplies the output of layer i."""
        B = int(xall.shape[0])
        out = [None] * self.L
        for i in range(1, self.fdepth):
            out[i - 1] = self._fg_scale(xall, i).reshape(B, self.h)
        return out

    # ------------------------------------------------------------------ chain
    def _a_vec(self, xp):
        """Readout coefficients $a = w \\odot x_0'$."""
        return xp * self.head.weight.view(1, self.h)

    def _readout(self, x):
        return self.head(x).squeeze(-1)

    def _gate_body(self, li, x0c):
        """Pre-activations of the field-local gate units, $A_{l,f} x_{0,f} + b_{l,f}$."""
        return torch.einsum("bcd,ckd->bck", x0c, self.A[li]) + self.b[li]

    def _mix(self, li, x):
        """Mixer $g_l = U_l r_l + c_l$."""
        return F.linear(x, self.U[li], self.c[li])

    @torch.no_grad()
    def _note_gate(self, li, e1):
        """Record sign flips and quantiles of the multiplicative factor during training."""
        if not self.training:
            return
        self._g_neg[li] += (e1 < 0).sum()
        self._g_tot[li] += e1.numel()
        self._g_min[li] = torch.minimum(self._g_min[li], e1.min().float())
        if self._field_capture:
            f = e1.detach().float().reshape(-1)
            if f.numel() > 1 << 20:
                f = f[:1 << 20]
            self._g_q[li, 0] = torch.quantile(f, 0.01)
            self._g_q[li, 1] = torch.quantile(f, 0.5)
            if li == self.L - 1:
                self._field_capture = False

    @torch.no_grad()
    def _note_pre(self, li, zpre):
        """Record which gate units were active during training."""
        if not self.training:
            return
        pos = zpre.detach() > 0
        self._z_alive[li] |= pos.any(dim=0)
        self._z_pos_sum[li] += pos.float().mean()
        self._z_pos_n[li] += 1

    def field_stats(self):
        """Diagnostics of the gates and of the penalty (reported, never used for decisions)."""
        tot = self._g_tot.clamp_min(1)
        return {
            "k": int(self.k), "gate_units": int(self.C * self.k),
            "gate_closed": [int(x) for x in (~self._z_alive).flatten(1).sum(1).tolist()],
            "gate_alive_frac": [float(a) / float(b) if b else float("nan")
                                for a, b in zip(self._z_pos_sum.tolist(), self._z_pos_n.tolist())],
            "gate_steps": [int(x) for x in self._z_pos_n.tolist()],
            "A_fro": [float(a.detach().norm()) for a in self.A],
            "U_fro": [float(u.detach().norm()) for u in self.U],
            "fgate": True, "fgroups": int(self.fgroups), "fdepth": int(self.fdepth),
            "beta_fg_absmax": float(self.beta_fg.detach().abs().max()),
            "Wfg_fro": float(self.Wfg.detach().norm()),
            "flip_frac": [float(x) for x in (self._g_neg.float() / tot.float()).tolist()],
            "e1_min": [float(x) for x in self._g_min.tolist()],
            "e1_q01": [float(x) for x in self._g_q[:, 0].tolist()],
            "e1_q50": [float(x) for x in self._g_q[:, 1].tolist()],
            "elems": [int(x) for x in self._g_tot.tolist()],
            **self._cf_stats(),
        }

    def _cf_stats(self):
        n = int(self._cf_n.item())
        if not n:
            return {"cf_steps": 0}
        vm = float(self._cf_v_sum.item()) / n
        dm = float(self._cf_d_sum.item()) / n
        om = float(self._cf_o_sum.item()) / n
        den = abs(dm) + abs(om)
        rows = int(self._cf_rows.item())
        return {"cf_steps": n, "cf_gh_n": int(GH_N), "cf_xi": list(GH_XI), "cf_lam": list(GH_LAM),
                "cf_V_mean": vm, "cf_A_mean": float(self._cf_a_sum.item()) / n,
                "cf_V_diag_mean": dm, "cf_V_off_mean": om,
                "cf_diag_share": abs(dm) / den if den else float("nan"),
                "cf_off_share": abs(om) / den if den else float("nan"),
                "cf_neg_V_rows": int(self._cf_neg.item()), "cf_rows": rows,
                "cf_neg_V_frac": int(self._cf_neg.item()) / rows if rows else float("nan")}

    def _clean_chain(self, xp, fs, want_r=False):
        """Clean forward pass from the recalibrated embedding ``xp``; returns
        ``(z, x_L, g_l, E1_l, r_l)`` with $E1_l = F_l \\odot (1 + g_l)$."""
        B, C, d, k = int(xp.shape[0]), self.C, self.d, self.k
        x0c = xp.view(B, C, d)
        x = xp
        gs, e1s = [], []
        rs = [] if want_r else None
        for li in range(self.L):
            zpre = self._gate_body(li, x0c)
            self._note_pre(li, zpre)
            r = F.relu(zpre)
            if want_r:
                rs.append(r)
            g = self._mix(li, r.reshape(B, C * k))
            e1 = 1.0 + g
            if fs[li] is not None:
                e1 = e1 * fs[li]
            self._note_gate(li, e1)
            x = x * e1
            gs.append(g)
            e1s.append(e1)
        return self._readout(x), x, gs, e1s, rs

    def closed_form_V(self, a, rs, e1s, fs, rho=None, rho_f=0.0):
        r"""Variance of the masked logit, $\hat V_{\mathrm{total}} = V_{\mathrm{diag}} + V_{\mathrm{off}} + V_{\mathrm{fdrop}}$ (Eqs. (22)-(24)).

        The recalibration factors $F_l$ are absorbed into the layer (Appendix A.5):
        $K_l$ is scaled by $F_l^2$ and the fan-out term reads $U_l^\top(F_l \odot a \odot P_{-l})$.
        $V_{\mathrm{diag}}$ uses the constructive non-negative recursion; $P_{-l}$ is a prefix product
        times a suffix product (no division). When ``rho_f > 0``, the field-level variance
        $V_{\mathrm{fdrop}} = \omega_f \sum_f (Z_f + G_f)^2$ is accumulated using the same
        per-layer sensitivity $t_l$ with zero additional matrix multiplications.
        Returns ``(V, V_diag, V_extra)`` where ``V_extra = V_off + V_fdrop``."""
        w = float(RHO if rho is None else rho)
        if not 0.0 <= w < 1.0:
            raise ValueError(f"rho must lie in [0, 1), got {w}")
        om = w / (1.0 - w)
        wf = float(0.0 if rho_f is None else rho_f)
        if not 0.0 <= wf < 1.0:
            raise ValueError(f"rho_f must lie in [0, 1), got {wf}")
        om_f = wf / (1.0 - wf) if wf > 0.0 else 0.0
        B, C, k, L = int(a.shape[0]), self.C, self.k, self.L
        if len(rs) != L or len(e1s) != L or len(fs) != L:
            raise AssertionError(f"closed_form_V needs {L} layers of r, E1 and F, "
                                 f"got {len(rs)}, {len(e1s)}, {len(fs)}")
        a2 = a * a
        Ks, rf = [], []
        for li in range(L):
            r_flat = rs[li].reshape(B, C * k)
            rf.append(r_flat)
            r2 = r_flat * r_flat
            U = self.U[li]
            Ks.append(F.linear(r2, U * U))
            if fs[li] is not None:
                Ks[li] = Ks[li] * (fs[li] * fs[li])
        Dl = torch.zeros_like(a2)
        Pi = torch.ones_like(a2)
        for li in range(L):
            E2 = e1s[li] * e1s[li]
            Bl = (1.0 + om) * (E2 + om * Ks[li])
            gap = om * E2 + (1.0 + om) * om * Ks[li]
            Dl = Bl * Dl + Pi * gap
            Pi = Pi * E2
        V_diag = (a2 * Dl).sum(-1)
        pre = [None] * L
        acc = torch.ones_like(a)
        for li in range(L):
            pre[li] = acc
            acc = acc * e1s[li]
        P_all = acc
        suf = [None] * L
        acc = torch.ones_like(a)
        for li in range(L - 1, -1, -1):
            suf[li] = acc
            acc = acc * e1s[li]
        V_off = torch.zeros_like(V_diag)
        G_f = torch.zeros(B, C, device=a.device, dtype=a.dtype) if om_f > 0.0 else None
        for li in range(L):
            s = a * pre[li] * suf[li]
            sf = s if fs[li] is None else s * fs[li]
            t = sf @ self.U[li]
            fan = ((rf[li] * t) ** 2).sum(-1)
            V_off = V_off + om * (fan - (s * s * Ks[li]).sum(-1))
            if G_f is not None:
                t_view = t.view(B, C, k)
                dr = rs[li] - F.relu(self.b[li])
                G_f = G_f + (dr * t_view).sum(-1)
        if om_f > 0.0:
            Z_f = (a * P_all).view(B, C, self.d).sum(-1)
            S_f = Z_f + G_f
            V_fdrop = om_f * (S_f * S_f).sum(-1)
            V_extra = V_off + V_fdrop
            return V_diag + V_extra, V_diag, V_extra
        return V_diag + V_off, V_diag, V_off

    @torch.no_grad()
    def _note_cf(self, V, A, V_diag, V_off):
        if not self.training:
            return
        Vf = V.detach().float()
        self._cf_v_sum += Vf.mean()
        self._cf_a_sum += A.detach().float().mean()
        self._cf_d_sum += V_diag.detach().float().mean()
        self._cf_o_sum += V_off.detach().float().mean()
        self._cf_n += 1
        self._cf_neg += (Vf < 0).sum()
        self._cf_rows += Vf.numel()

    def forward(self, xall, return_moments=False, rho=None, cf=False, rho_f=0.0):
        """Clean forward pass. Returns ``(z, extra)``: ``extra`` holds the moments when
        ``return_moments`` is set and the penalty terms ``extra['cf']`` when ``cf`` is set."""
        if xall.dim() != 2 or int(xall.shape[1]) != self.h:
            raise AssertionError(f"input shape {tuple(xall.shape)} does not match (B, h={self.h})")
        xp0 = self._x0p(xall)
        fs = self._fg_layer_factors(xall)
        z_bar, xL, gs, e1s, rs = self._clean_chain(xp0, fs, want_r=bool(cf))
        mom = None
        if return_moments:
            mom = {"g": gs, "E1": e1s, "a": self._a_vec(xp0), "xL": xL}
        if cf:
            a_vec = self._a_vec(xp0)
            V, V_d, V_o = (self.closed_form_V(a_vec, rs, e1s, fs, rho=rho, rho_f=rho_f)
                           if float(rho_f or 0.0) > 0.0
                           else self.closed_form_V(a_vec, rs, e1s, fs, rho=rho))
            A = gh_softplus_gap(z_bar, V)
            self._note_cf(V, A, V_d, V_o)
            mom = mom or {}
            mom["cf"] = {"V": V, "A": A, "V_diag": V_d, "V_off": V_o}
        return z_bar, mom

    def analytic_mu(self, mom):
        """Mean logit over masks without the readout bias, $\\sum_j a_j \\prod_l E1_{l,j}$."""
        p1 = None
        for e1 in mom["E1"]:
            p1 = e1 if p1 is None else p1 * e1
        return (mom["a"] * p1).sum(-1)

    @torch.no_grad()
    def assert_gate_source(self, B=8, seed=20260825):
        """Check that the gate of layer 2 does not move when the output of layer 1 changes,
        i.e. that the gates read $x_0$ and not the carrier (condition (C1))."""
        if self.L < 2:
            return None
        dev = next(self.parameters()).device
        b0 = self.c[0]
        dt = b0.dtype
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        x = torch.randn(int(B), self.h, generator=gen, dtype=torch.float64).to(dev).to(dt)
        _z, m0 = self.forward(x, return_moments=True)
        g2_before = m0["g"][1].clone()
        e1_before = m0["E1"][0].clone()
        delta = 1.0 + float(b0.detach().abs().max())
        b0.add_(delta)
        try:
            _z, m1 = self.forward(x, return_moments=True)
            g2_after = m1["g"][1].clone()
            x1_moved = not torch.equal(e1_before, m1["E1"][0])
        finally:
            b0.sub_(delta)
        if not x1_moved:
            raise AssertionError("gate-source check is void: shifting the layer-1 bias did not change E1_1")
        moved = not torch.equal(g2_before, g2_after)
        if moved:
            raise AssertionError("the layer-2 gate moved with the layer-1 output: the gates do not read x_0")
        return bool(moved)

    def n_params(self):
        actual = sum(p.numel() for p in self.parameters())
        want = expected_params_flocal(self.L, self.M, self.C, self.d, self.fgroups, self.fdepth)
        if actual != want:
            raise AssertionError(f"parameter count {actual:,} differs from the formula {want:,}")
        return actual

    def flops_per_sample(self):
        return flocal_flops_per_sample(self.L, self.M, self.C, self.d, self.fgroups, self.fdepth)

    def assert_shapes(self, C=None, factory=False):
        """Compare every parameter shape with ``field_local_shapes``; with ``factory=True`` also
        check the initialization (Xavier-normal spread, zero biases, zero ``beta_fg``)."""
        h = h_from_Cd(self.C, self.d)
        k = field_local_k(self.C, h, self.M)
        if k != self.k:
            raise AssertionError(f"k recomputed as {k}, the tower was built with {self.k}")
        want = field_local_shapes(self.L, self.M, self.C, self.d, self.fgroups, self.fdepth)
        got = {n: tuple(p.shape) for n, p in self.named_parameters()}
        if got != want:
            raise AssertionError(f"tower shapes {got} differ from the expected {want}")
        if C is not None and int(C) != self.C:
            raise AssertionError(f"tower built for C={self.C}, dataset has C={C}")
        self.n_params()
        if factory:
            for li in range(self.L):
                for name, p, fan_in, fan_out in ((f"A.{li}", self.A[li], self.d, k),
                                                 (f"U.{li}", self.U[li].detach(), self.C * k, h)):
                    std_want = math.sqrt(2.0 / (fan_in + fan_out))
                    n = int(p.numel())
                    tol = max(0.1, 8.0 * 0.447 / math.sqrt(n))
                    std_got = float(p.detach().float().std())
                    if not (1 - tol) * std_want <= std_got <= (1 + tol) * std_want:
                        raise AssertionError(f"{name} initial std {std_got:.6f}, expected "
                                             f"{std_want:.6f} (+-{tol:.0%}, n={n:,})")
                for name, p in ((f"b.{li}", self.b[li]), (f"c.{li}", self.c[li])):
                    dev = float(p.detach().float().abs().max())
                    if dev != 0.0:
                        raise AssertionError(f"{name} must start at zero, max deviation {dev:g}")
            dev = float(self.beta_fg.detach().double().abs().max())
            if dev != 0.0:
                raise AssertionError(f"beta_fg must start at zero, max deviation {dev:g}")
            if float(self.Wfg.detach().abs().max()) == 0.0:
                raise AssertionError("Wfg is all zero at initialization: with beta_fg = 0 both "
                                     "gradients would vanish")
            _wstd = math.sqrt(2.0 / (2.0 * self.C))
            _n = int(self.Wfg.numel())
            _tol = max(0.1, 8.0 * 0.447 / math.sqrt(_n))
            _got = float(self.Wfg.detach().float().std())
            if not (1 - _tol) * _wstd <= _got <= (1 + _tol) * _wstd:
                raise AssertionError(f"Wfg initial std {_got:.6f}, expected {_wstd:.6f} "
                                     f"(+-{_tol:.0%}, n={_n:,})")
        return h


# ----------------------------------------------------------------------------- full model
class SingleTower(nn.Module):
    """Embedding layer (categorical, numeric and multi-valued fields) followed by the tower."""

    def __init__(self, C, vocab, cfg, device):
        super().__init__()
        L, M, kappa, rho, spec = validate_spec(cfg, C=C)
        self.C, self.d, self.device = int(C), int(cfg.d), device
        self.vocab = list(vocab)
        self.world = str(getattr(cfg, "world", "") or "")
        self.n_num = int(_dataset.NUMERIC_HEAD.get(self.world, 0))
        self.n_cat = self.C - self.n_num
        self.assert_field_split()
        self.slots = _dataset.dataset_slots(self.world)
        off = torch.zeros(self.n_cat, dtype=torch.long, device=device)
        off[1:] = torch.tensor(self.vocab[:-1], device=device).cumsum(0)
        if self.slots is not None:
            off = torch.repeat_interleave(off, torch.tensor(self.slots, dtype=torch.long, device=device))
        self.register_buffer("offset", off)
        self.assert_seq_shape()
        self.emb = nn.Embedding(int(sum(self.vocab)), self.d).to(device)
        nn.init.normal_(self.emb.weight, std=float(cfg.emb_init_std))
        if self.n_num > 0:
            # Numeric fields: value times a learned d-vector, Xavier-normal with fan (1, d).
            _w = torch.empty(self.n_num, self.d, device=device)
            nn.init.normal_(_w, mean=0.0, std=math.sqrt(2.0 / (1.0 + self.d)))
            self.register_parameter("wnum", nn.Parameter(_w))
        else:
            self.register_parameter("wnum", None)
        self.assert_numeric_shape()
        self.tower = FieldLocalTower(device, C=self.C, d=self.d, L=L, M=M, spec=spec)
        self.tower.assert_shapes(C=self.C, factory=True)
        self.tower.assert_gate_source()
        self.assert_emb_shape()
        self.L, self.M, self.kappa, self.rho = L, M, float(kappa), float(rho)
        self.rho_f = float(getattr(cfg, "rho_f", 0.0) or 0.0)
        self.spec = self.tower.spec
        self.loss_form = str(getattr(cfg, "loss", "") or "")

    def embed(self, X, xnum=None):
        """Field embeddings of shape (B, C, d); numeric fields come first."""
        if self.slots is not None:
            Ecat = self._pool_seq(X)
        else:
            Ecat = self.emb(X.long() + self.offset)
        if self.n_num == 0:
            if xnum is not None:
                raise ValueError(f"dataset {self.world!r} has no numeric fields, got xnum {tuple(xnum.shape)}")
            return Ecat
        if xnum is None:
            raise ValueError(f"dataset {self.world!r} has {self.n_num} numeric fields but no xnum was passed")
        if xnum.dim() != 2 or int(xnum.shape[1]) != self.n_num:
            raise ValueError(f"xnum has shape {tuple(xnum.shape)}, expected (B, {self.n_num})")
        if int(xnum.shape[0]) != int(Ecat.shape[0]):
            raise ValueError(f"xnum batch size {int(xnum.shape[0])} differs from X ({int(Ecat.shape[0])})")
        Enum = xnum.to(Ecat.dtype).unsqueeze(-1) * self.wnum.unsqueeze(0)
        return torch.cat([Enum, Ecat], dim=1)

    def _pool_seq(self, X):
        """Mean-pool the slots of multi-valued fields (padding id 0 is ignored)."""
        want = _dataset.dataset_slots(self.world)
        if int(X.shape[1]) != int(sum(want)):
            raise ValueError(f"dataset {self.world!r}: X has {int(X.shape[1])} columns, "
                             f"expected {int(sum(want))} from the slot table {want}")
        Ecols = self.emb(X.long() + self.offset)
        parts, c = [], 0
        for s_f in want:
            if s_f == 1:
                parts.append(Ecols[:, c:c + 1])
            else:
                m = (X[:, c:c + s_f] != 0).to(Ecols.dtype)
                num = (Ecols[:, c:c + s_f] * m.unsqueeze(-1)).sum(1)
                parts.append((num / (m.sum(1, keepdim=True) + 1e-12)).unsqueeze(1))
            c += s_f
        E = torch.cat(parts, 1)
        if tuple(E.shape[1:]) != (len(want), self.d):
            raise ValueError(f"pooled shape {tuple(E.shape)}, expected (B, {len(want)}, {self.d})")
        return E

    def feats(self, X, xnum=None):
        """Flattened tower input $x_0$ of shape (B, C*d)."""
        V = self.embed(X, xnum)
        return V.reshape(V.shape[0], self.C * self.d)

    def forward(self, X, return_x=False, need_moments=None, xnum=None):
        """Returns ``(z, info)``. In training with ``loss='cf'`` and ``kappa > 0`` the penalty
        terms are in ``info['cf']``; evaluation is always one clean forward pass."""
        xall = self.feats(X, xnum)
        cf_on = self.training and self.loss_form == "cf" and float(self.kappa) > 0
        need_mom = bool(need_moments) or bool(return_x)
        if cf_on:
            _cf_kw = {"return_moments": need_mom, "cf": True, "rho": self.rho}
            if self.rho_f > 0.0:
                _cf_kw["rho_f"] = self.rho_f
            z, mom = self.tower(xall, **_cf_kw)
            info = {"cf": mom.pop("cf")}
            if return_x:
                info["x0"], info["xL"] = xall, mom["xL"]
            if mom:
                info["moments"] = mom
            return z, info
        z, mom = self.tower(xall, return_moments=need_mom)
        info = {}
        if mom is not None:
            info["moments"] = mom
        if return_x:
            info["x0"], info["xL"] = xall, mom["xL"]
        return z, info

    def aux_loss(self, z, info):
        """Closed-form penalty $\\kappa \\cdot \\mathrm{mean}\\,A(z, \\hat V)$, or None when $\\kappa = 0$."""
        if self.kappa <= 0:
            return None
        cf = info.get("cf")
        if cf is None:
            raise RuntimeError("kappa > 0 but the forward pass produced no penalty terms")
        return float(self.kappa) * cf["A"].mean()

    @torch.no_grad()
    def moment_gates(self, X, atol=1e-05, rtol=0.0001, xnum=None):
        """Check that the closed-form mean equals the clean logit (Proposition 4.1)."""
        was = self.training
        self.eval()
        dev = next(self.parameters()).device
        z, info = self.forward(X.to(dev), return_x=True, need_moments=True,
                               xnum=None if xnum is None else xnum.to(dev))
        mom = info["moments"]
        mu = self.tower.head.bias.view(()) + self.tower.analytic_mu(mom)
        gap = (mu - z).abs()
        e1min = min(float(e1.min()) for e1 in mom["E1"])
        if was:
            self.train()
        return {"mu_gate": bool(torch.allclose(mu, z, atol=atol, rtol=rtol)),
                "mu_max_abs_gap": float(gap.max()),
                "mu_max_rel_gap": float((gap / z.abs().clamp_min(1e-06)).max()),
                "factor_min": e1min, "rows": int(X.shape[0]), "kappa": self.kappa, "rho": self.rho,
                "field_stats": self.tower.field_stats()}

    def n_params(self):
        return int(sum(p.numel() for p in self.parameters()))

    def n_params_emb(self):
        return int(self.emb.weight.numel())

    def assert_field_split(self):
        """The vocabulary list plus the numeric fields must cover exactly C fields."""
        if self.n_num < 0 or self.n_num >= self.C:
            raise ValueError(f"dataset {self.world!r}: numeric field count {self.n_num} not in [0, {self.C})")
        if len(self.vocab) + self.n_num != self.C:
            raise ValueError(f"dataset {self.world!r}: {len(self.vocab)} vocabularies + {self.n_num} "
                             f"numeric fields != C={self.C}")
        return True

    def assert_seq_shape(self):
        """Offsets must point every slot of a multi-valued field to that field's sub-table."""
        want = _dataset.dataset_slots(self.world)
        off = self.offset
        if want is None:
            if tuple(off.shape) != (self.n_cat,):
                raise ValueError(f"dataset {self.world!r}: offsets {tuple(off.shape)}, expected ({self.n_cat},)")
            return True
        if len(want) != self.C or self.n_num != 0:
            raise ValueError(f"dataset {self.world!r}: slot table {want} has length {len(want)}, "
                             f"C={self.C}, numeric fields {self.n_num} (must be 0)")
        if tuple(off.shape) != (int(sum(want)),):
            raise ValueError(f"dataset {self.world!r}: offsets {tuple(off.shape)}, expected ({int(sum(want))},)")
        base, c = 0, 0
        for j, s_f in enumerate(want):
            if not bool((off[c:c + s_f] == base).all()):
                raise ValueError(f"dataset {self.world!r}: field {j} slot offsets "
                                 f"{off[c:c + s_f].tolist()}, expected all {base}")
            base += int(self.vocab[j])
            c += s_f
        return True

    def assert_numeric_shape(self):
        want = int(_dataset.NUMERIC_HEAD.get(self.world, 0))
        w = getattr(self, "wnum", None)
        if want == 0:
            if w is not None:
                raise ValueError(f"dataset {self.world!r} has no numeric fields but wnum exists")
            return True
        if w is None:
            raise ValueError(f"dataset {self.world!r} has {want} numeric fields but no wnum")
        if tuple(w.shape) != (want, self.d):
            raise ValueError(f"wnum has shape {tuple(w.shape)}, expected {(want, self.d)}")
        return True

    def assert_emb_shape(self):
        V = int(sum(self.vocab))
        got = tuple(self.emb.weight.shape)
        if got != (V, self.d):
            raise AssertionError(f"embedding table {got}, expected {(V, self.d)}")
        h = h_from_Cd(self.C, self.d)
        if h != int(self.tower.h):
            raise AssertionError(f"h=C*d recomputed as {h}, the tower was built with {self.tower.h}")
        return True

    def flops_per_sample(self):
        return self.tower.flops_per_sample()

    def summary(self):
        s = (f"FLMNet L={self.L} M={self.M} h=C*d={self.tower.h} kappa={self.kappa:g} rho={self.rho:g}")
        if self.loss_form == "cf":
            s += f" (omega={self.rho / (1.0 - self.rho):.4g})"
        return (s + f"; tower params {self.tower.n_params():,}, embedding {self.n_params_emb():,}, "
                f"{self.flops_per_sample():,} multiply-adds per sample")
