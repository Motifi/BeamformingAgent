"""Archive the completed development study's source and hash the selected results."""
import json
import hashlib
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from d2d_beamforming.simulation import ROOT, file_digest
from .data import PROTOCOL_ID
from .rescore import RESULTS


def main():
    study = json.loads((RESULTS/'paired-results.json').read_bytes())
    selected = study['selected']
    for registration in (RESULTS/'model').glob('*/seed-*/config.json'):
        config = json.loads(registration.read_bytes())
        hashes = dict(config.get('source_sha256', {}))
        if 'variant_sha256' in config:
            hashes['model_range.py'] = config['variant_sha256']
        for name, expected in hashes.items():
            if file_digest(ROOT/'d2d_history'/name) == expected:
                continue
            with ZipFile(RESULTS/'source-snapshots'/f'{expected}.zip') as old:
                original = old.read(f'd2d_history/{name}')
            if hashlib.sha256(original).hexdigest() != expected:
                raise ValueError(f'Missing original source for {registration}: {name}')
    code = sorted(p for package in ('d2d_history','d2d_beamforming','d2d_inkling','d2d_horizon')
                  for p in (ROOT/package).glob('*.py'))
    code += [ROOT/'scripts'/f for f in ('audit_temporal_csi.py','score_sync_csi_references.py')]
    code += sorted((ROOT/'protocol').glob('*.json'))
    code += [ROOT/'requirements.txt', ROOT/'requirements-gpu.txt']
    code += sorted((ROOT/'tests').glob('test*history*.py')) + [ROOT/'tests/test_variable_sync_csi.py']
    archive = RESULTS/'development-source.zip'
    with ZipFile(archive,'w',compression=ZIP_DEFLATED) as zipped:
        for path in sorted(set(code)):
            zipped.write(path,path.relative_to(ROOT).as_posix())
    checkpoints = []
    for seed in range(3):
        directory = RESULTS/'model'/selected/f'seed-{seed}'
        meta = json.loads((directory/'metrics.json').read_bytes())
        ckpt = directory/'checkpoint.pt'
        if file_digest(ckpt) != meta['checkpoint_sha256']:
            raise ValueError(f'Checkpoint changed: {ckpt}')
        audit = json.loads((directory/'trained-inference-audit.json').read_bytes())
        timing = json.loads((directory/'latency-replay.json').read_bytes())
        if audit['checkpoint_sha256']!=meta['checkpoint_sha256'] or timing['frames']!=624:
            raise ValueError(f'Missing trained inference or batch-one replay: {ckpt}')
        checkpoints.append(dict(seed=seed, path=ckpt.relative_to(ROOT).as_posix(), sha256=file_digest(ckpt),
            frame_archive_sha256=file_digest(directory/'frames.npz'), backbone=meta['backbone']))
    files = [RESULTS/p for p in ('development-source.zip','dev-maps-seeds.csv','dev-rescored.json',
                                 'main-dev.csv','history-length.csv','learning-curves.csv','paired-results.json',
                                 'paired-ablations.csv','latency.csv','training-generalization.json')]
    files.extend(RESULTS/'model'/selected/f for f in ('solver-probe.json','physical-readout.json'))
    files.append(RESULTS/'temporal-order'/selected/'summary.json')
    files.extend(sorted((RESULTS/'source-snapshots').glob('*.zip')))
    baselines = [p for f in ('summary.json','dev-beams.npz','dev-posterior.npz','calibration.npz')
                 for p in (RESULTS/'baseline').glob('k*/'+f)]
    payload = dict(protocol_id=PROTOCOL_ID, stage='development', selected=selected,
                   development_gate_passed=study['development_gate_passed'], seeds=checkpoints,
                   data_registration_sha256=file_digest(ROOT/'protocol/splits.json'),
                   environment=dict(torch=torch.__version__, numpy=np.__version__, gpu=torch.cuda.get_device_name()),
                   sha256={p.relative_to(ROOT).as_posix():file_digest(p) for p in sorted(files + baselines)})
    (RESULTS/'development-manifest.json').write_text(json.dumps(payload,indent=2)+'\n', encoding='utf-8')
    print(f'{selected}: archived {len(set(code))} source/protocol files; verified three checkpoints')


if __name__ == '__main__':
    main()
