"""Structured solver head over the backbone's last-layer hidden states.

Token layout (see ``d2d_inkling/schema.py``): tokens 0..63 are links in canonical
row-major order (position ``p = r*8 + j`` for Rx slot ``r`` and Tx slot ``j``),
tokens 64..71 are Rx queries and tokens 72..79 are Tx queries. The head keeps one
shared readout trunk for all 80 tokens and only four small role heads (direction,
price, link, lambda) on top; there are no per-Tx or per-link parameters. For every
Tx ``j`` it assembles the Hermitian positive-definite system
``A_j = lambda_j I + sum_{r != j} a_r G[r, j]``, solves ``A_j u_j = d_j`` by
batched Cholesky and normalizes to unit power ``TX_POWER``:
``W[j] = sqrt(TX_POWER) * u_j / ||u_j||``.

Precision: ``forward`` first disables any active autocast around itself, casts
the hidden states to float32, computes every head output in float32 and assembles
and solves the linear systems in complex64. The integration layer also calls the
head outside low-precision autocast, but the head stays correct inside one. The
Cholesky solve and unit-norm projections stay inside the autograd graph.
"""
import math

import torch

from .schema import N_PORT, N_QUERY, N_RX, N_TOKEN, N_TX, TX_POWER, ModelConfig

# Token positions derived once from the canonical row-major link layout.
_ROWS = torch.arange(N_RX)[:, None].expand(N_RX, N_TX).reshape(-1)
_COLS = torch.arange(N_TX)[None, :].expand(N_RX, N_TX).reshape(-1)
_OFF_DIAGONAL = _ROWS != _COLS
DIRECT_POSITIONS = (_ROWS * N_TX + _COLS)[~_OFF_DIAGONAL]    # [8] tokens p = r*8 + r
CROSS_POSITIONS = (_ROWS * N_TX + _COLS)[_OFF_DIAGONAL]      # [56] tokens p = r*8 + j, r != j
CROSS_ROWS = _ROWS[_OFF_DIAGONAL]                           # [56] Rx slot of each cross token
CROSS_COLS = _COLS[_OFF_DIAGONAL]                           # [56] Tx slot of each cross token
RX_QUERY_POSITIONS = torch.arange(N_RX * N_TX, N_RX * N_TX + N_QUERY)
TX_QUERY_POSITIONS = torch.arange(N_RX * N_TX + N_QUERY, N_TOKEN)

# Link-head output layout: s_raw, then the complex unit column q (re, im), rho_raw, pi_raw.
# NOTE: the task text says "Linear(readout_dim -> 13)" but its itemized layout
# s(1) + q(8) + rho(1) + pi(4) sums to 14; diag(pi) over 4 ports needs 4 logits.
LINK_DIM = 1 + 2 * N_PORT + 1 + N_PORT                      # 14

NORM_EPS = 1e-12      # near-zero ||u|| threshold; u is unit-scale, W = sqrt(P) * u / ||u||
POWER_RTOL = 3e-5     # per-Tx power tolerance of the repo scorer
POWER_ATOL = 1e-10


class SolverArithmeticError(ArithmeticError):
    """Raised when no finite unit-power beam can be solved for a batch.

    ``diagnostics`` carries the partially assembled diagnostics dict, including
    the ``failures`` list of ``(batch, tx, reason)`` triples, so callers can
    report exactly what failed instead of receiving garbage silently.
    """

    def __init__(self, message: str, diagnostics: dict | None = None):
        super().__init__(message)
        self.diagnostics = diagnostics if diagnostics is not None else {}


def _index_pairs(mask: torch.Tensor) -> list[tuple[int, int]]:
    """(batch, tx) coordinates of the True entries of a [B, 8] bool mask, row-major."""
    return [(int(b), int(j)) for b, j in mask.nonzero(as_tuple=False).tolist()]


def _direction_fallback(d: torch.Tensor) -> torch.Tensor:
    """Deterministic unit direction for d complex [..., N_PORT]: one-hot at argmax |d|.

    Ties resolve to the lowest port index, so an exactly-zero d yields e_0. The
    result is a constant with respect to d (no gradient flows through it).
    """
    index = torch.argmax(d.abs(), dim=-1)
    return torch.nn.functional.one_hot(index, num_classes=d.shape[-1]).to(torch.complex64)


def _unit_columns(q_raw: torch.Tensor) -> torch.Tensor:
    """Normalize complex columns [..., N_PORT]; exact-zero columns fall back to e_0."""
    norm = torch.linalg.vector_norm(q_raw, dim=-1, keepdim=True)
    zero = norm == 0
    safe = torch.where(zero, torch.ones_like(norm), norm.clamp_min(torch.finfo(norm.dtype).tiny))
    fallback = torch.zeros_like(q_raw)
    fallback[..., 0] = 1
    return torch.where(zero, fallback, q_raw / safe)


def _finalize_beams(u: torch.Tensor, d: torch.Tensor, *, per_frame: bool = False):
    """Scale solve outputs to unit power with the deterministic near-zero fallback.

    ``W = sqrt(TX_POWER) * u / ||u||``; when ``||u_j|| <= NORM_EPS`` (so
    ``||u_j|| * sqrt(TX_POWER)`` is far below any physical scale) the beam becomes
    the constant one-hot direction of ``_direction_fallback(d_j)`` instead.
    Returns W complex64 [B, 8, 4] and either the total count or one count per frame.
    """
    norm = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
    fallback = norm <= NORM_EPS
    safe = torch.where(fallback, torch.ones_like(norm), norm)
    unit = u / safe
    w = torch.where(fallback, _direction_fallback(d), unit)
    counts = fallback.sum(dim=(1, 2)).tolist() if per_frame else int(fallback.sum())
    return math.sqrt(TX_POWER) * w, counts


def _condition_numbers(cholesky_diag: torch.Tensor) -> torch.Tensor:
    """float64 [B, 8] estimate (max/min)^2 of the Cholesky factor diagonal; always finite."""
    diag = cholesky_diag.to(torch.float64)
    low = diag.amin(-1).clamp_min(torch.finfo(torch.float64).tiny)
    return (diag.amax(-1) / low).square()


def _nonfinite_failures(w: torch.Tensor) -> list[tuple[int, int, str]]:
    """(batch, tx, reason) for every beam row containing non-finite entries."""
    bad = ~torch.isfinite(w)
    return [(b, j, "non-finite beam after fallback") for b, j in _index_pairs(bad.any(-1))]


def _scatter_square(values: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """Place per-cross-link scalars [B, 56, 1] into a [B, 8, 8] matrix (0 on the diagonal)."""
    out = torch.zeros(values.shape[0], N_RX, N_TX, dtype=values.dtype, device=values.device)
    out[:, rows, cols] = values.squeeze(-1)
    return out


def _hermitian_solve(
    A: torch.Tensor, d: torch.Tensor, ridge: float
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Batched Cholesky solve of ``A u = d`` for Hermitian positive-definite A.

    A complex64 [B, 8, 4, 4], d complex64 [B, 8, 4]. Systems whose Cholesky
    factorization fails retry once with ``A + ridge * I``; if the retry also
    fails, raises SolverArithmeticError naming the failing (batch, tx) pairs
    rather than returning garbage. Returns (u [B, 8, 4], Cholesky diagonal
    [B, 8, 4], number of retried systems); the solve stays in the autograd graph.
    """
    L, info = torch.linalg.cholesky_ex(A)
    retries = 0
    if bool((info != 0).any()):
        failed = info != 0
        eye = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)
        L_ridged, ridged_info = torch.linalg.cholesky_ex(A + ridge * eye)
        L = torch.where(failed[..., None, None], L_ridged, L)
        retries = int(failed.sum())
        still = failed & (ridged_info != 0)
        if bool(still.any()):
            pairs = _index_pairs(still)
            failures = [(b, j, "cholesky singular after ridge retry") for b, j in pairs]
            raise SolverArithmeticError(
                f"Cholesky solve failed for (batch, tx) pairs {pairs} even after a {ridge:g} ridge",
                {"failures": failures},
            )
    y = torch.linalg.solve_triangular(L, d.unsqueeze(-1), upper=False)
    u = torch.linalg.solve_triangular(L.mH, y, upper=True).squeeze(-1)
    return u, L.diagonal(dim1=-2, dim2=-1).real, retries


class SolverHead(torch.nn.Module):
    """Reads only last-layer hidden states; shared readout trunk (no per-Tx or per-link parameters)."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.solver_dtype != "complex64":
            raise ValueError(f"solver_dtype must be 'complex64', got {config.solver_dtype!r}")
        self.scale_max = float(config.scale_max)
        self.lambda_min = float(config.lambda_min)
        self.lambda_max = float(config.lambda_max)
        self.price_scale = float(config.price_scale)
        if config.price_mode not in ("learned", "fixed", "identity"):
            raise ValueError(f"unknown price_mode {config.price_mode!r}")
        self.price_mode = str(config.price_mode)
        self.hidden_size = config.hidden
        self.trunk = torch.nn.Sequential(
            torch.nn.Linear(self.hidden_size, config.readout_dim),
            torch.nn.GELU(),
            torch.nn.Linear(config.readout_dim, config.readout_dim),
        )
        self.direction_head = torch.nn.Linear(config.readout_dim, 2 * N_PORT)
        self.price_head = torch.nn.Linear(config.readout_dim, 1)
        self.link_head = torch.nn.Linear(config.readout_dim, LINK_DIM)
        self.lambda_head = torch.nn.Linear(config.readout_dim, 1)
        self.register_buffer("direct_positions", DIRECT_POSITIONS, persistent=False)
        self.register_buffer("rx_query_positions", RX_QUERY_POSITIONS, persistent=False)
        self.register_buffer("tx_query_positions", TX_QUERY_POSITIONS, persistent=False)
        self.register_buffer("cross_positions", CROSS_POSITIONS, persistent=False)
        self.register_buffer("cross_rows", CROSS_ROWS, persistent=False)
        self.register_buffer("cross_cols", CROSS_COLS, persistent=False)
        self.reset_head_parameters()

    def reset_head_parameters(self) -> None:
        """Untrained defaults: unit prices and lambdas, weak links, tiny random directions.

        The trunk keeps PyTorch's default initialization.
        """
        torch.nn.init.zeros_(self.direction_head.weight)
        torch.nn.init.normal_(self.direction_head.bias, mean=0.0, std=0.02)
        # Zero price logits: a_r = price_scale / 8 = 1 with price_scale = 8.
        torch.nn.init.zeros_(self.price_head.weight)
        torch.nn.init.zeros_(self.price_head.bias)
        # Sigmoid(bias) = (1 - lambda_min) / (lambda_max - lambda_min) gives lambda = 1.
        frac = (1.0 - self.lambda_min) / (self.lambda_max - self.lambda_min)
        torch.nn.init.zeros_(self.lambda_head.weight)
        torch.nn.init.constant_(self.lambda_head.bias, math.log(frac / (1.0 - frac)))
        # Links: s = 0.1, rho = 1/2, pi uniform, q random small.
        torch.nn.init.zeros_(self.link_head.weight)
        torch.nn.init.zeros_(self.link_head.bias)
        link_frac = 0.1 / self.scale_max
        torch.nn.init.constant_(self.link_head.bias[0], math.log(link_frac / (1.0 - link_frac)))
        torch.nn.init.normal_(self.link_head.weight[1:1 + 2 * N_PORT], mean=0.0, std=0.02)

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Solve beams from last-layer hidden states [B, 80, hidden_size] float32.

        Returns (W complex64 [B, 8, 4] with per-Tx power exactly TX_POWER, and a
        diagnostics dict). The head disables any active autocast around itself
        and computes all readouts in float32 and the assembly/solve in complex64.
        """
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            return self._solve(hidden)

    def _solve(self, hidden: torch.Tensor) -> tuple[torch.Tensor, dict]:
        if hidden.ndim != 3 or tuple(hidden.shape[1:]) != (N_TOKEN, self.hidden_size):
            raise ValueError(f"expected hidden [B, {N_TOKEN}, {self.hidden_size}], got {tuple(hidden.shape)}")
        hidden = hidden.to(torch.float32)
        batch = hidden.shape[0]
        tokens = self.trunk(hidden)                                   # [B, 80, R] float32

        # Transmit directions from the direct link tokens (p = r*8 + r, per Tx slot j).
        d_raw = self.direction_head(tokens[:, self.direct_positions])  # [B, 8, 8]
        d = torch.complex(d_raw[..., :N_PORT], d_raw[..., N_PORT:])    # [B, 8, 4] complex64

        # Receiver prices from the Rx query tokens. Ablations: "fixed" keeps a_r == 1
        # (no learning, constant unit prices); "identity" drops the interference term
        # entirely (A_j = lambda_j I, a pure direction solve).
        alpha = self.price_head(tokens[:, self.rx_query_positions]).squeeze(-1)
        price = self.price_scale * torch.softmax(alpha, dim=-1)        # [B, 8]
        if self.price_mode == "fixed":
            price = torch.ones_like(price)
        elif self.price_mode == "identity":
            price = torch.zeros_like(price)

        # Regularization from the Tx query tokens.
        lam_raw = self.lambda_head(tokens[:, self.tx_query_positions]).squeeze(-1)
        lambdas = self.lambda_min + (self.lambda_max - self.lambda_min) * torch.sigmoid(lam_raw)

        # Cross-link spatial matrices from the cross-link tokens.
        links = self.link_head(tokens[:, self.cross_positions])         # [B, 56, LINK_DIM]
        scales = self.scale_max * torch.sigmoid(links[..., 0:1])       # s in (0, scale_max)
        q = _unit_columns(torch.complex(links[..., 1:1 + N_PORT], links[..., 1 + N_PORT:1 + 2 * N_PORT]))
        rho = torch.sigmoid(links[..., 9:10])                          # rho in (0, 1)
        pi = torch.softmax(links[..., 10:14], dim=-1)                  # pi on the simplex
        gram = q.unsqueeze(-1) * q.unsqueeze(-2).conj()                 # q q^H, Hermitian
        g_cross = scales[..., None] * (
            rho[..., None] * gram + (1.0 - rho[..., None]) * torch.diag_embed(pi).to(gram.dtype)
        )
        g = torch.zeros(batch, N_RX, N_TX, N_PORT, N_PORT,
                        dtype=torch.complex64, device=hidden.device)   # diagonal unused
        g[:, self.cross_rows, self.cross_cols] = g_cross

        # A_j = lambda_j I + sum_{r != j} a_r G[r, j], Hermitian positive definite.
        eye = torch.eye(N_PORT, dtype=torch.complex64, device=hidden.device)
        system = torch.einsum("br,brjkp->bjkp", price.to(g.dtype), g) + lambdas[:, :, None, None] * eye

        u, cholesky_diag, ridge_retries = _hermitian_solve(system, d, self.lambda_min)
        w, fallbacks = _finalize_beams(u, d, per_frame=True)

        power = (w.real.square() + w.imag.square()).sum(-1)            # [B, 8]
        power_target = torch.full_like(power, TX_POWER)
        diagnostics = {
            "fallback_directions": sum(fallbacks),
            "fallbacks_per_frame": fallbacks,
            "failures": _nonfinite_failures(w),
            "condition_numbers": _condition_numbers(cholesky_diag),
            "price": price,
            "lambdas": lambdas,
            "scales": _scatter_square(scales, self.cross_rows, self.cross_cols),
            "rho": _scatter_square(rho, self.cross_rows, self.cross_cols),
            "power_ok": bool(torch.allclose(power, power_target, rtol=POWER_RTOL, atol=POWER_ATOL)),
            "A": system,
            "cholesky_diag": cholesky_diag,
            "ridge_retries": ridge_retries,
        }
        if diagnostics["failures"]:
            pairs = [(b, j) for b, j, _ in diagnostics["failures"]]
            raise SolverArithmeticError(f"Non-finite beams for (batch, tx) pairs {pairs}", diagnostics)
        return w, diagnostics
