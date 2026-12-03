"""Reproduce fixed-power conditional sample-average WMMSE from frozen causal posteriors."""
import math

import numpy as np
import torch

from ._wmmse_ops import SampleMatrices, conventional_beams, posterior, sphere_solve, unit_beams
from .evaluation import protocol, verified_file
from .metrics import TX_POWER, score_physical


@torch.inference_mode()
def solve_frame(mean, covariance, weights, identity, budget):
    """Solve one frame. Posterior rows are normalized by sqrt(P/noise); physical W is in sqrt(watt)."""
    map_id, route, frame = identity
    center = torch.as_tensor(mean)[None]
    variance = torch.as_tensor(covariance)[None]
    draw_seed = 731773 + int(map_id) * 10000 + int(route) * 100 + int(frame)
    samples = posterior(center, variance, budget["draws"], draw_seed)
    operators = SampleMatrices(samples.to(torch.complex128))
    weight = torch.as_tensor(weights, dtype=torch.float64)[None, None, None]
    links, ports = mean.shape[-2:]
    diagonal = torch.eye(links, dtype=torch.bool)
    starts = list(conventional_beams(center.to(torch.complex128)).values())
    generator = torch.Generator().manual_seed(1719)
    for _ in range(budget["random_starts"]):
        random = torch.randn((1, links, ports), generator=generator, dtype=torch.complex128)
        starts.append(unit_beams(random))
    directions = torch.stack(starts, dim=1)

    def objective(beams):
        response = operators.receive(beams)
        direct = response.diagonal(dim1=-2, dim2=-1)
        power = response.real.square() + response.imag.square()
        signal = power.diagonal(dim1=-2, dim2=-1)
        interference = 1 + power.masked_fill(diagonal, 0).sum(-1)
        value = (torch.log1p(signal / interference) * weight).sum(-1).mean(-1) / math.log(2)
        price = weight * signal / (interference * (interference + signal))
        drive = weight * direct / interference
        return value, price, drive

    value, price, drive = objective(directions)
    converged = 0
    for step in range(1, budget["steps"] + 1):
        matrix, rhs = operators.update(price, drive)
        directions = sphere_solve(matrix, rhs)
        updated, price, drive = objective(directions)
        delta = updated - value
        if delta.amin() < -2e-6:
            raise ArithmeticError("WMMSE conditional sample objective decreased")
        converged = converged + 1 if delta.abs().amax() < budget["tolerance"] else 0
        value = updated
        if converged == 3:
            break
    best = value[0].argmax()
    beam = directions[0, best].to(samples.dtype) * TX_POWER**0.5
    return beam.numpy(), step, value[0, best].item()


def reproduce(map_id=None, transmit_frame=None):
    """Re-solve the selected decisions on CPU, then independently score W on the raw channel."""
    experiment = protocol()
    if transmit_frame is not None and not experiment["first_frame"] <= transmit_frame <= experiment["last_frame"]:
        raise ValueError("The registered transmit frames are 25 through 143")
    entries = [row for row in experiment["routes"] if map_id is None or map_id == row["map"]]
    if not entries:
        raise ValueError(f"Unknown map {map_id}")
    torch.set_num_threads(1)
    for row in entries:
        with np.load(verified_file(row, "posterior"), allow_pickle=False) as frozen:
            means, covariances = frozen["mean"], frozen["covariance"]
            frames, weights = frozen["frames"], frozen["weights"]
        selected = np.arange(len(frames)) if transmit_frame is None else np.flatnonzero(frames == transmit_frame)
        rebuilt, iterations, objectives = [], [], []
        for index in selected:
            identity = (row["map"], row["route"], int(frames[index]))
            beam, count, objective = solve_frame(means[index], covariances[index], weights, identity, experiment["budget"])
            rebuilt.append(beam)
            iterations.append(count)
            objectives.append(objective)
        # TX-time channel is read only after generation of all selected beams.
        with np.load(verified_file(row, "channel"), allow_pickle=False) as raw:
            _, wsr, _ = score_physical(raw["h"][frames[selected]], np.stack(rebuilt), weights, float(raw["noise_w"]))
        with np.load(verified_file(row, "beam"), allow_pickle=False) as reference:
            expected = reference["quality_wsr"][selected]
            np.testing.assert_allclose(wsr, expected, rtol=2e-5, atol=2e-5)
            np.testing.assert_allclose(objectives, reference["wmmse_sample_objective"][selected], rtol=2e-5, atol=2e-5)
            iteration_delta = int(np.max(np.abs(reference["wmmse_iterations"][selected] - iterations)))
        print(f"map {row['map']}, {len(selected)} frames, WSR {wsr.mean():.8f} bit/s/Hz, "
              f"max |WSR difference| {np.max(np.abs(wsr - expected)):.3g}, "
              f"max iteration difference {iteration_delta}", flush=True)
