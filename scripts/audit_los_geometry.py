"""Compare the archived single-path LOS channel against analytic free-space propagation.

Uses only the registered development panel, target frames 32..63, and the preceding
snapshots. This checks complex phase and array direction over 12 ms, without beams
or WSR optimization. Run with python -m scripts.audit_los_geometry [--write-results].
"""
import argparse
import json

import numpy as np

from d2d_beamforming.simulation import ROOT, data_path, panel


FRAMES = np.arange(31, 64)
LIGHT_SPEED = 299792458.0
OUTPUT = ROOT / "results/horizon/los-geometry-check.json"


def audit():
    cohort = panel("dev")
    entries = cohort.verified_entries()
    single = {key: [] for key in ("analytic", "observed", "error", "phase_error")}
    multipath = []
    coverage = {}
    for m, r, path in entries:
        with np.load(data_path(ROOT / path), allow_pickle=False) as data:
            h = data["h"][FRAMES].astype(np.complex128)
            displacement = data["rx"][FRAMES, :, None, :] - data["tx"][None, None, :, :]
            distance = np.linalg.norm(displacement, axis=-1)
            paths = data["paths"][FRAMES]
            los = data["los"][FRAMES]
            carrier = float(data["carrier_hz"])
            np.testing.assert_array_equal(data["boresight_enu"], [1, 0, 0])
            np.testing.assert_allclose(np.diff(data["time"][FRAMES]), 0.012)
        if h.shape != (33, 8, 8, 4) or np.any(distance == 0) or carrier != 3.5e9:
            raise ValueError(f"Unsupported registered geometry for map {m}, route {r}")
        # East-facing 4-element horizontal ULA runs along North (+y in ENU).
        # With half-wavelength spacing, port phase is pi * port_index * u_y.
        u_y = displacement[..., 1] / distance
        delta_phase = np.pi * np.diff(u_y, axis=0)[..., None] * (np.arange(4) - 1.5)
        steering_overlap = np.exp(1j * delta_phase).mean(axis=-1)
        analytic = np.abs(steering_overlap)**2

        product = (h[1:] * h[:-1].conj()).sum(axis=-1)
        energy = np.sum(np.abs(h)**2, axis=-1)
        denominator = energy[1:] * energy[:-1]
        valid = denominator > 0
        observed = np.divide(np.abs(product)**2, denominator, where=valid,
                             out=np.zeros_like(denominator))
        one_los = (paths == 1) & los
        mask = one_los[1:] & one_los[:-1] & valid
        expected_phase = (-2 * np.pi * carrier / LIGHT_SPEED * np.diff(distance, axis=0)
                          + np.angle(steering_overlap))
        phase_error = np.angle(product[mask] * np.exp(-1j * expected_phase[mask]))
        for name, values in (("analytic", analytic[mask]), ("observed", observed[mask]),
                             ("error", np.abs(analytic[mask] - observed[mask])),
                             ("phase_error", np.abs(phase_error))):
            single[name].append(values)
        if np.any(mask):
            coverage[f"{m}-{r}"] = dict(adjacent_pairs=int(mask.sum()),
                                       unique_links=int(np.any(mask, axis=0).sum()))
        stable_multi = (paths[1:] > 1) & (paths[1:] == paths[:-1]) & (los[1:] == los[:-1])
        multipath.append(observed[valid & stable_multi])

    values = {name: np.concatenate(parts) for name, parts in single.items()}
    multi = np.concatenate(multipath)
    if not values["observed"].size or not multi.size:
        raise ValueError("No comparable channel pairs")
    return dict(
        panel=cohort.id, verified_files=len(entries), maps=len({m for m, _, _ in entries}),
        send_frames=[32, 63], send_opportunities=32*len(entries), lag_ms=12, carrier_hz=3.5e9,
        definition="Squared inner product of unit four-port rows, invariant to a common phase. "
                   "Compare adjacent nonzero channels; LOS flags and total valid path counts are archived.",
        single_path_los=dict(
            adjacent_pairs=len(values["observed"]), routes_with_pairs=coverage,
            median_analytic_squared_overlap=float(np.median(values["analytic"])),
            median_observed_squared_overlap=float(np.median(values["observed"])),
            max_absolute_overlap_error=float(np.max(values["error"])),
            max_absolute_phase_step_error_rad=float(np.max(values["phase_error"])),
            phase_reference="Phase of the four-port inner product predicted by free-space "
                            "path length change and far-field array steering at both endpoints."),
        stable_count_multipath=dict(adjacent_pairs=len(multi),
                                    median_observed_squared_overlap=float(np.median(multi)),
                                    note="Same path count (>1) and LOS flag at both endpoints. "
                                         "Path identity across frames is unavailable."),
        scope="Analytic single-path control. This does not validate multipath time evolution "
              "or the rate loss of a multi-link beamforming strategy against measurements.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-results", action="store_true")
    args = parser.parse_args()
    output = json.dumps(audit(), indent=2, allow_nan=False)
    if args.write_results:
        temp = OUTPUT.with_suffix(".tmp")
        temp.write_text(output + "\n", encoding="utf-8")
        temp.replace(OUTPUT)
    print(output)
