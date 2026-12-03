"""Development-only K24 test of parallel transport and direct Hermitian-matrix extrapolation."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

from time import perf_counter

import numpy as np

from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT, TX_POWER, file_digest
from d2d_history.baseline import aggregate, batch, save_npz, write_json
from d2d_history.baseline_solver import solve
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .predict_doppler import fb_ar, predict
from .predict_risk import posterior
from .v3_spatial_modes import phase_align


CONFIG = ("multiscale", 2., 1e-5)
BASE = ROOT / "results/optimization-v2"
OUT = ROOT / "results/optimization-v3/gram"
CANDIDATE = "hidden-rate-transfer-hidden-multiscale-implicit-t1024-k24-n32-s8-multiple-matched-ranked"
DRY = BASE / "confirmation-dryrun" / CANDIDATE / "empirical-dev-scale1-n64-steps64-64"
CAL = BASE / "prediction/k24-multiscale-2.0-1e-05-backtest-risk/calibration.npz"
METHODS = ("raw", "parallel_transport", "gram")
CROSS = ~np.eye(8, dtype=bool)
UPPER = np.triu_indices(4, 1)
WIDTHS = ((4, 3, 1e-6), (6, 3, 1e-5), (8, 4, 1e-5), (12, 6, 3e-5),
          (16, 8, 1e-4), (24, 12, 1e-4))


def transport(x):
    # Put each row into its successor's phase frame, ending in the phase of the latest observed row.
    steps = np.angle((x[:, :-1].conj() * x[:, 1:]).sum(-1))
    phase = np.zeros(x.shape[:-1])
    phase[:, :-1] = np.cumsum(steps[:, ::-1], axis=1)[:, ::-1]
    return x * np.exp(1j * phase)[..., None]


def pack_gram(row):
    # Isometric real representation of a Hermitian 4x4 matrix in the Frobenius norm.
    G = row.conj()[..., :, None] * row[..., None, :]
    off = G[..., UPPER[0], UPPER[1]] * np.sqrt(2.)
    return np.concatenate((np.abs(row)**2, off.real, off.imag), axis=-1)


def row_from_gram(vector):
    G = np.zeros((*vector.shape[:-1], 4, 4), dtype=complex)
    i = np.arange(4)
    G[..., i, i] = vector[..., :4]
    off = (vector[..., 4:10] + 1j * vector[..., 10:]) / np.sqrt(2.)
    G[..., UPPER[0], UPPER[1]] = off
    G[..., UPPER[1], UPPER[0]] = off.conj()
    values, vectors = np.linalg.eigh(G)
    return vectors[..., -1].conj() * np.sqrt(values[..., -1:].clip(0))


def predict_gram(history):
    series = pack_gram(history)
    proposals, risks = [], []
    for width, order, ridge in WIDTHS:
        proposals.append(fb_ar(series[:, -width:], order, ridge).real)
        errors = []
        for age in (1, 2):
            hist = series[:, max(0, 24-age-width):24-age]
            forecast = fb_ar(hist, min(order, hist.shape[1]-1), ridge).real
            err = ((series[:, -age]-forecast)**2).sum(-1)
            scale = (hist**2).sum(-1).max(1)
            errors.append(err / np.maximum(scale, 1e-35))
        risks.append((2*errors[0] + errors[1]) / 3)
    weights = (np.stack(risks) + CONFIG[2])**(-CONFIG[1])
    weights /= weights.sum(0)
    return row_from_gram((np.stack(proposals) * weights[..., None]).sum(0))


def forecast_metrics(estimate, truth, beams):
    # estimate and truth are in sqrt(P/noise) units, the four physical beam policies use full Tx power.
    unit = beams / np.sqrt(TX_POWER)
    p = abs(np.einsum("brtp,bktp->bkrt", estimate, unit))**2
    target = abs(np.einsum("brtp,bktp->bkrt", truth, unit))**2
    err = p - target
    err[..., ~CROSS] = 0
    true_norm = (abs(truth)**2).sum(-1)[:, CROSS]
    size = (abs(estimate)**2).sum(-1)[:, CROSS]
    overlap = abs((estimate.conj()*truth).sum(-1)[:, CROSS])**2
    direction = 1 - np.clip(overlap / np.maximum(true_norm * size, 1e-35), 0., 1.)
    valid = true_norm > 1e-14
    return dict(cross_power_mae_noise=np.abs(err[..., CROSS]).mean((1, 2)),
                rx_interference_mae_noise=np.abs(err.sum(-1)).mean((1, 2)),
                cross_logpower_mae=np.abs(np.log1p(p[..., CROSS])-np.log1p(target[..., CROSS])).mean((1, 2)),
                direction_loss=(direction*valid).sum(1) / np.maximum(valid.sum(1), 1),
                direction_loss_energy_weighted=(direction*true_norm).sum(1)/np.maximum(true_norm.sum(1), 1e-35))


def main():
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    routes = load_routes("dev")
    ids = np.asarray([(r.map_id, r.route_id, f) for r in routes for f in r.frames])
    assert ids.shape == (624, 3)
    stored = []
    for tag in ("control", "0", "1", "2"):
        with np.load(DRY / f"{tag}.npz") as data:
            np.testing.assert_array_equal(ids, np.column_stack([data[k] for k in ("map_id", "route", "frame")]))
            stored.append(data["beam"])
    stored = np.stack(stored, axis=1)
    with np.load(CAL) as d:
        calibration, inflation = d["covariance"], d["inflation"]
    metrics = {m: {} for m in METHODS}
    forecasts = []
    offset = 0
    for r in routes:
        gain = np.sqrt(TX_POWER / r.noise_w)
        for fs in np.array_split(r.frames, 3):
            x = batch(r, 24, fs)
            raw, cov = posterior(x, CONFIG, calibration)
            raw *= gain
            scaled = x.astype(complex)*gain
            estimates = dict(raw=raw, parallel_transport=phase_align(predict(transport(scaled), CONFIG), raw),
                             gram=phase_align(predict_gram(scaled), raw))
            weights = np.broadcast_to(r.weights, (len(fs), 8)).copy()
            forecasts.append((estimates, cov*(gain**2)*inflation, weights, r, fs))
            # Store the causal predictions before comparing them with send-frame CSI.
            truth = r.h[fs].astype(complex)*gain
            for method, mu in estimates.items():
                for k,v in forecast_metrics(mu, truth, stored[offset:offset+len(fs)]).items():
                    metrics[method].setdefault(k, []).append(v)
            offset += len(fs)
    assert offset == len(ids)
    diag = {}
    for m, fields in metrics.items():
        diag[m] = {}
        for k, arr in fields.items():
            summary = aggregate(*ids[:, :2].T, np.concatenate(arr))
            diag[m][k] = dict(mean=summary["mean_wsr_bit_s_hz"], map_mean=summary["map_wsr"],
                              route_mean=summary["route_wsr"])
    write_json(OUT / "power-and-direction.json", diag)
    print("Direction and power diagnostics", {m:{k:round(v["mean"], 6) for k,v in f.items()}
                                               for m,f in diag.items()}, flush=True)
    scores = {m:[] for m in METHODS}
    output = {m:[] for m in METHODS}
    forecast_seconds = perf_counter()-start
    for estimates,cov,weights,r,fs in forecasts:
        for m,mu in estimates.items():
            w = solve(mu, cov, weights, count=32, steps=32, random_starts=2, tolerance=1e-6, fixed_steps=True)[0]
            output[m].append(w)
            scores[m].append(score_physical(r.h[fs], w, r.weights, r.noise_w)[1])
    wsr = {m:aggregate(*ids[:, :2].T, np.concatenate(arr)) for m,arr in scores.items()}
    paired = {m:paired_maps([rec["map_wsr"]], wsr["raw"]["map_wsr"]) for m,rec in wsr.items()}
    for m in METHODS:
        save_npz(OUT / f"{m}.npz", map_id=ids[:, 0], route=ids[:, 1], frame=ids[:, 2],
                 beam=np.concatenate(output[m]), wsr=np.concatenate(scores[m]))
    report = dict(protocol="mobile-d2d-sync-variable-history-v1", k=24, frames=624, maps=8, routes=16,
                  forecast="Same six causal widths, lag orders and ridge penalties. Alternative rows phase-aligned to raw mean for common random draws.",
                  metrics="Errors evaluated on the four archived actual development policies (control and model seeds 0,1,2), averaged equally. Direction is one minus squared normalized row overlap for nonzero true cross-links.",
                  solver="Same train-fitted raw multiscale covariance, 32 common draws, MRT, leakage, two fixed random starts, 32 fixed WMMSE iterations.",
                  source_sha256=file_digest(ROOT/"d2d_opt/v3_gram.py"),
                  posterior_sha256=file_digest(CAL), seconds=perf_counter()-start, forecast_seconds=forecast_seconds,
                  wsr=wsr, paired_vs_raw=paired, forecast_metrics=diag)
    write_json(OUT / "summary.json", report)
    print("WSR", {m:round(rec["model"],5) for m,rec in paired.items()}, flush=True)


if __name__ == "__main__":
    main()
