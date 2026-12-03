"""Run both final policies on original, replaced-future, and truncated development recordings."""
from .v3_blend_runtime import BlendPolicy, METHODS, OUT, PROTOCOL_ID, TX_POWER
from pathlib import Path
import hashlib
import numpy as np
import torch
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import save_npz, write_json
from d2d_history.data import history, load_routes


def digest(x):
    return hashlib.sha256(x.tobytes(order="C")).hexdigest()


def main():
    torch.set_num_threads(2)
    seed, send_frame = 0, 44
    r = next(r for r in load_routes("dev") if (r.map_id, r.route_id)==(2000, 0))
    changed = r.h.copy()
    changed[send_frame:] = -changed[send_frame:] + (9e-5+7e-5j)
    np.testing.assert_array_equal(changed[:send_frame], r.h[:send_frame])
    assert np.all(changed[send_frame:] != r.h[send_frame:])
    truncated = r.h[:send_frame].copy()
    variants = {"original": r.h, "replaced": changed, "truncated": truncated}
    policy = BlendPolicy(seed)
    folder = OUT/"beam-blend"/f"seed-{seed}"
    checks, saved = {}, {}
    for method in METHODS:
        outputs, powers = [], []
        entries = {}
        for name, recording in variants.items():
            observation = history(recording, send_frame, 24)[None]
            beam = policy(observation, r.weights[None], r.noise_w, method)[0]
            torch.cuda.synchronize()
            power = (abs(beam)**2).sum(-1)
            entries[name] = dict(recording_frames=len(recording), history_sha256=digest(observation),
                                 beam_sha256=digest(beam), tx_power_w=power.tolist())
            outputs.append(beam)
            powers.append(power)
        for w, p in zip(outputs[1:], powers[1:], strict=True):
            np.testing.assert_array_equal(w, outputs[0])
            np.testing.assert_array_equal(p, powers[0])
        np.testing.assert_allclose(powers[0], TX_POWER, rtol=0, atol=2e-19)
        checks[method] = dict(exactly_equal_beams=True, exactly_equal_tx_powers=True, records=entries,
                              max_tx_power_error_w=float(np.max(abs(powers[0]-TX_POWER))))
        saved[method] = np.stack(outputs)
    save_npz(folder/"future-isolation.npz", **saved)
    write_json(folder/"future-isolation.json", dict(protocol=PROTOCOL_ID, seed=seed,
               map_id=r.map_id, route=r.route_id, frame=send_frame, changed_complex_entries=changed[send_frame:].size,
               truncated_after_frame=send_frame-1, history_frames=[send_frame-24,send_frame-1], checks=checks,
               artifacts_sha256={p.name:file_digest(p) for p in (Path(__file__), Path(__file__).with_name("v3_blend_runtime.py"), folder/"future-isolation.npz")}))
    print("Two final policies, three recordings each: all physical beams and Tx powers exactly equal.", flush=True)


if __name__ == "__main__":
    main()
