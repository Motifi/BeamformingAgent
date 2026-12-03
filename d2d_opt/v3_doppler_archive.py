"""Archive and verify the exact fitted and scored development-source revisions."""
import hashlib
import json
from pathlib import Path

from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import write_json
from .v3_doppler import OUT


def run():
    dest=OUT/"sources"
    hashes={}
    def store(rel,content):
        path=dest/rel
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() and path.read_bytes()!=content:
            raise ValueError(f"Refusing to replace an archived source: {rel}")
        if not path.exists():path.write_bytes(content)
        hashes[str(rel).replace("\\","/")]=file_digest(path)
    files=list(Path(__file__).parent.glob("v3_doppler*.py"))
    files.extend(ROOT/"d2d_opt"/name for name in ("v3_direction.py","v3_direction_api.py","v3_direction_eval.py",
        "v3_direction_control.py","v3_spatial_modes.py","v3_spatial_eval.py","v3_local_risk.py","portfolio.py","rate_rank.py",
        "predict_doppler.py","predict_nonlinear.py"))
    files.extend(ROOT/f for f in ("d2d_history/baseline.py","d2d_history/baseline_solver.py","d2d_history/baseline_predictor.py",
        "d2d_history/baseline_refine.py","d2d_history/data.py","d2d_history/statistics.py","d2d_beamforming/metrics.py"))
    for path in files:store(path.relative_to(ROOT),path.read_bytes())
    evaluator=ROOT/"d2d_opt/v3_doppler_eval.py"
    current=evaluator.read_bytes().decode("utf8")
    left=current.index("\n\ndef prepare_variant(")
    right=current.index("\n\ndef prepare(seed):",left)
    old=(current[:left]+current[right:]).replace('choices=("prepare","prepare-variant","solve")','choices=("prepare","solve")')
    old=old.replace('    elif a.action=="prepare-variant":prepare_variant(a.seed,a.variant)\n','').encode("utf8")
    registration=json.loads((OUT/"seed-0/point-diagnostics.json").read_bytes())
    if hashlib.sha256(old).hexdigest()!=registration["eval_sha256"]:raise ValueError("Unmatched seed-0 evaluation revision")
    store(Path("seed0-original/d2d_opt/v3_doppler_eval.py"),old)
    declared=json.loads((OUT/"train-basis.json").read_bytes())["source_sha256"]
    if hashes["d2d_opt/v3_doppler.py"]!=declared:raise ValueError("Training-basis source differs from its fitted revision")
    write_json(dest/"sha256.json",hashes)
    print(len(hashes),"verified source files",flush=True)


if __name__=="__main__":run()
