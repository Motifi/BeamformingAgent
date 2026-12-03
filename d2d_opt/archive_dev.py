"""Create a deterministic source bundle and hash index of the current development evidence."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import write_json
from .dev_review import OUT

def run():
    read=lambda p:json.loads(p.read_bytes())
    report=read(OUT/'dev-review.json')
    sources=set()
    for pkg in ('d2d_opt','d2d_history','d2d_beamforming','d2d_inkling','tests','protocol'):
        for p in (ROOT/pkg).rglob('*'):
            if p.suffix in {'.py','.cu','.json'}:sources.add(p)
    for p in (OUT/'learned').glob('*/seed-*/*.py'): sources.add(p)
    for p in (ROOT/'docs').glob('*.md'):sources.add(p)
    for p in ('requirements.txt','requirements-gpu.txt','README.md','AGENTS.md'):
        if (ROOT/p).exists():sources.add(ROOT/p)
    bundle=OUT/'development-sources.zip'
    with ZipFile(bundle.with_suffix('.tmp'),mode='w',compression=ZIP_DEFLATED) as z:
        for p in sorted(sources):
            name=p.relative_to(ROOT).as_posix()
            item=ZipInfo(name,date_time=(1980,1,1,0,0,0));item.compress_type=ZIP_DEFLATED
            z.writestr(item,p.read_bytes())
    bundle.with_suffix('.tmp').replace(bundle)
    artefacts={bundle,OUT/'dev-review.json',OUT/'DEVELOPMENT.md',OUT/'ROUND_LOG.md',OUT/'history-development.png'}
    for p in (OUT/'selection-frozen/dev-review.json', OUT/'history-paired.md',OUT/'history-paired.json',
              OUT/'candidate-ceiling.json',OUT/'NEXT-EXPERIMENT.md',
              OUT/'delivery/strong-control/frames.npz',OUT/'delivery/README.md'):
        if p.exists():artefacts.add(p)
    for rows in report['controls'].values():
        for row in rows.values():artefacts.add(ROOT/row['beam_file'])
    for group in report['groups'].values():
        for row in group['seeds'].values():artefacts.add(ROOT/row['beam_file'])
    for name in ('learned','prediction','learned-posterior','delivery','empirical-risk*','rate-rank*','portfolio',
                 'rank-transfer*','hidden-empirical','coordinate','motion-gate','local-innovation','mechanisms','confirmation-dryrun'):
        for d in OUT.glob(name):
            if not d.is_dir():continue
            for p in d.rglob('*'):
                if p.suffix in {'.pt','.json'} or p.name in {'calibration.npz','weights.npz','train-residuals.npz'}:
                    if p.name!='checkpoint.tmp' and p.is_file(): artefacts.add(p)
    idx={p.relative_to(ROOT).as_posix():file_digest(p) for p in sorted(artefacts) if p.is_file()}
    write_json(OUT/'development-index.json',dict(protocol=report['protocol'],frames=624,sha256=idx,
          scope='Development evidence only. A manifest of observations and code, separate from the immutable confirmation lock. The source archive contains registered split metadata but no raw trajectories.'))
    print(len(sources),'source files;',len(idx),'development artifacts;',file_digest(bundle))
def verify():
    index=json.loads((OUT/'development-index.json').read_bytes())['sha256']
    for name,h in index.items():
        if file_digest(ROOT/name)!=h:raise ValueError('Artifact changed: '+name)
    print('Verified',len(index),'development artifacts')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--verify',action='store_true')
    if p.parse_args().verify:verify()
    else:run()
