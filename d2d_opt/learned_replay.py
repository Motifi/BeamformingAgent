"""Replay one archived development checkpoint and verify its independent physical scores."""
import argparse
import importlib.util
import inspect
import hashlib
import json
import sys
import types
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from d2d_beamforming.simulation import file_digest
from d2d_history.audit import audit_inference
from d2d_history.data import history, load_routes
from d2d_history.train import write_json


def load_run(folder):
    config = json.loads((folder / "config.json").read_bytes())
    metrics = json.loads((folder / "metrics.json").read_bytes())
    if file_digest(folder / "checkpoint.pt") != metrics["checkpoint_sha256"]:
        raise ValueError("Checkpoint content differs from recorded SHA-256")
    for file, sha in config["source_sha256"].items():
        if file_digest(folder / file) != sha:
            raise ValueError(f"Source content differs from recorded SHA-256 for {file}")
    signature=json.dumps(config["source_sha256"],sort_keys=True).encode("utf8")
    package = "_beamformer_replay_"+hashlib.sha256(signature).hexdigest()[:16]
    module = types.ModuleType(package)
    module.__path__ = [str(folder.resolve())]
    sys.modules[package] = module
    for stem in ("learned", "learned_train"):
        name = f"{package}.{stem}"
        spec = importlib.util.spec_from_file_location(name, folder / f"{stem}.py")
        child = importlib.util.module_from_spec(spec)
        sys.modules[name] = child
        spec.loader.exec_module(child)
    train = sys.modules[f"{package}.learned_train"]
    args = argparse.Namespace(**config["arguments"])
    options = dict(context=getattr(args, "context", "lfm"),risk=getattr(args, "risk", False),
                   k=config["history"],adapter=getattr(args,"adapter","frozen"),
                   projection=getattr(args,"projection",False),implicit=getattr(args,"implicit",False),
                   enhanced=getattr(args,"enhanced",False),samples=getattr(args,"samples",0))
    cls = train.LearnedBeamformer
    model = cls(**{key:value for key,value in options.items() if key in inspect.signature(cls).parameters}).cuda().eval()
    ck = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
    if model.backbone.revision != ck["revision"]:
        raise ValueError("Pretrained revision changed")
    model.tokenizer.load_state_dict(ck["tokenizer"])
    model.head.load_state_dict(ck["head"])
    if ck.get("forecast") and model.forecast is not None:
        model.forecast.load_state_dict(ck["forecast"])
    if ck.get("adapters"):
        model.backbone.load_adapter_state_dict(ck["adapters"])
    if "calibration_sha256" in config:
        path=train.table(config["history"]) if getattr(args,"enhanced",False) else train.calibration_path(config["history"],args.risk)
        if file_digest(path)!=config["calibration_sha256"]:
            raise ValueError("The recorded calibration table changed")
    return model,train,args,config,metrics


def verify(folder,retrain=False):
    model,train,args,config,metrics = load_run(folder)
    dev = load_routes("dev")
    with torch.inference_mode():
        def predict(obs, weights, noise):
            tensors = (torch.from_numpy(np.copy(obs))[None].cuda(),
                       torch.tensor(weights.copy(),dtype=torch.float32,device="cuda")[None],
                       torch.tensor([noise],device="cuda"))
            return model(*tensors,args.eval_refine)[0][0].cpu().numpy()
        frame = dev[0].frames[0]
        k = config["history"]
        check = audit_inference(predict,dev[0],frame,k)
        if k>1:
            observed = history(dev[0].h,frame,k)
            reordered = predict(observed[::-1],dev[0].weights,dev[0].noise_w)
            original = predict(observed,dev[0].weights,dev[0].noise_w)
            check["reversed_history_max_abs_beam_change"] = float(abs(reordered-original).max())
            if check["reversed_history_max_abs_beam_change"]==0:
                raise AssertionError("Reversed CSI history gave an identical physical beam")
        result = train.score(model,dev,args,folder,save=False)
    np.testing.assert_allclose(result["wsr"],metrics["wsr"],rtol=2e-7,atol=2e-6)
    write_json(folder/"replay.json",dict(checkpoint_sha256=metrics["checkpoint_sha256"],audit=check,**result))
    print(folder,result["wsr"],check,flush=True)
    if retrain:
        del model
        torch.cuda.empty_cache()
        with TemporaryDirectory(dir=folder.parent) as tmp:
            args.name=str(Path(tmp).resolve())
            train.run(args,load_routes("train"),dev,config["seed"])
            output=Path(tmp)/f"seed-{config['seed']}"
            reproduced=json.loads((output/"metrics.json").read_bytes())
            np.testing.assert_allclose(reproduced["wsr"],metrics["wsr"],rtol=2e-7,atol=2e-6)
            write_json(folder/"retraining-verification.json",dict(seed=config["seed"],
                       expected_wsr=metrics["wsr"],retrained_wsr=reproduced["wsr"],
                       training_schedule_sha256=config["draw_sha256"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders",type=Path,nargs="+")
    p.add_argument("--retrain",action="store_true")
    args=p.parse_args()
    for folder in args.folders:
        verify(folder,args.retrain)
