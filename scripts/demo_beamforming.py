"""Run the null-direction generator and physical WSR scorer on synthetic complex CSI."""
import numpy as np

from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_history.data import history
from d2d_opt.v4_nulls import codebook, powers, unit, world_sweeps


def choose_beam(observation, weights, noise_w):
    """Return one physical beam from the synthetic example's known motion model."""
    normalized = observation * np.sqrt(TX_POWER / noise_w)
    motion = np.angle(normalized[1:] * normalized[:-1].conj()).mean(axis=0)
    center = normalized[-1] * np.exp(1j * motion)
    uncertainty = np.linspace(-0.025, 0.025, 8)
    worlds = center[None] * np.exp(1j * uncertainty[:, None, None, None] * np.arange(4))
    tx = np.arange(8)
    anchors = unit(np.stack([normalized[-1, tx, tx].conj(), center[tx, tx].conj()]))
    bank = codebook(worlds[None], weights[None], anchors[None])[0]
    received = powers(worlds[None], bank[None])
    indices = world_sweeps(received[0], weights, starts=tx % 2)
    candidates = bank[indices, tx]
    repeated_worlds = np.tile(worlds, (len(candidates), 1, 1, 1))
    repeated_beams = np.repeat(candidates * np.sqrt(TX_POWER), len(worlds), axis=0)
    _, conditional_wsr, _ = score_physical(
        repeated_worlds / np.sqrt(TX_POWER), repeated_beams, weights, 1.
    )
    best = conditional_wsr.reshape(len(candidates), len(worlds)).mean(axis=1).argmax()
    return candidates[best] * np.sqrt(TX_POWER)


def main():
    rng = np.random.default_rng(31)
    count = 24
    noise_w = 1e-9
    shape = (8, 8, 4)
    row = 0.01 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    motion = rng.uniform(-0.3, 0.3, size=shape)
    series = row * np.exp(1j * np.arange(count + 1)[:, None, None, None] * motion)
    weights = np.ones(8)

    observed = history(series[:count], count, count)
    beam = choose_beam(observed, weights, noise_w)
    _, wsr, power = score_physical(series[count:], beam[None], weights, noise_w)
    print(f"Synthetic K={count} prediction | WSR {wsr[0]:.3f} bit/s/Hz")
    print(f"Beam {beam.shape} | max transmitter-power error {np.max(abs(power - TX_POWER)):.2e} W")


if __name__ == "__main__":
    main()
