"""Replay registered development decisions and run one immutable locked confirmation."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile

for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'

import numpy as np
import torch
from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT,TX_POWER,data_path,file_digest,panel
from d2d_history.baseline import aggregate,batch,save_npz,write_json
from d2d_history.data import PROTOCOL_ID,Route,load_routes
from d2d_history.statistics import paired_maps
from .confirmation_engine import Control,Method
from .confirmation_spec import BASE,DEFAULT,SEEDS,fingerprint,manifest,read,specification


DRY=ROOT/BASE/'confirmation-dryrun'
FORMAL=ROOT/BASE/'confirmation'
ROLES=('control','0','1','2')


def policy(spec,role):
    torch.set_num_threads(2)
    return Control(spec['control']) if role=='control' else Method(spec['method'],int(role))


def route_beams(route,spec,role,model):
    method=spec['method'];k=method['k']
    # Replay the original training evaluation batch partition for the model.
    if role=='control': width=13 if spec['control']['solver']=='protected' else 10
    else: width=8
    splits=max(1,int(np.ceil(len(route.frames)/width)))
    pieces=[]
    for fs in np.array_split(route.frames,splits):
        observation=batch(route,k,fs)
        w=np.broadcast_to(route.weights,(len(fs),8)).copy()
        pieces.append(model(observation,w,route.noise_w))
    result=np.concatenate(pieces)
    if result.shape!=(len(route.frames),8,4) or not np.iscomplexobj(result) or not np.isfinite(result).all():
        raise ValueError('Invalid physical output beam')
    np.testing.assert_allclose((abs(result)**2).sum(-1),TX_POWER,rtol=3e-5,atol=1e-10)
    return result


def summarize(routes,beams):
    offset=0; first=[]; updated=[]; maps=[];route_ids=[];frames=[]
    for r in routes:
        stop=offset+len(r.frames);w=beams[offset:stop]
        truth=r.h[r.frames]
        updated.extend(score_physical(truth,w,r.weights,r.noise_w)[1])
        first.extend(score_physical(truth,np.broadcast_to(w[:1],w.shape),r.weights,r.noise_w)[1])
        frames.extend(r.frames);maps.extend([r.map_id]*len(w));route_ids.extend([r.route_id]*len(w));offset=stop
    if offset!=len(beams):raise ValueError('Missing or extra beam in scored panel')
    ids=dict(map_id=np.asarray(maps),route=np.asarray(route_ids),frame=np.asarray(frames))
    data=dict(**ids,beam=beams,wsr=np.asarray(updated),first_wsr=np.asarray(first))
    scores=dict(updated=aggregate(ids['map_id'],ids['route'],data['wsr']),first=aggregate(ids['map_id'],ids['route'],data['first_wsr']))
    return data,scores


def dry_role(spec,role):
    if role not in ROLES:raise ValueError('Unknown replay role')
    folder=DRY/spec['candidate']/spec['control_name'];folder.mkdir(parents=True,exist_ok=True)
    frozen=manifest(spec);source_hash=fingerprint(frozen)
    routes=load_routes('dev');model=policy(spec,role)
    if role!='control' and spec['method']['head']=='ranked':
        chunks=[]
        for r in routes:
            for fs in np.array_split(r.frames,int(np.ceil(len(r.frames)/8))):
                x=batch(r,spec['method']['k'],fs);w=np.broadcast_to(r.weights,(len(fs),8)).copy()
                chunks.append(model.read_hidden(x,w,r.noise_w))
        del model.model
        torch.cuda.empty_cache()
        print(f'Raw LFM decode complete for seed {role}; backbone released before CPU ranking',flush=True)
        beams=np.concatenate([model.rank(values) for values in chunks])
    else:
        beams=np.concatenate([route_beams(r,spec,role,model) for r in routes])
    data,scores=summarize(routes,beams)
    ref=spec['dev_reference'][role]
    path=ROOT/ref['path']
    if file_digest(path)!=ref['sha256']:raise ValueError('Changed development reference')
    with np.load(path,allow_pickle=False) as z:
        for key in ('map_id','route','frame'):
            raw=z['send_frame'] if key=='frame' and key not in z.files else z[key]
            np.testing.assert_array_equal(data[key],raw)
        delta=np.abs(data['wsr']-z['wsr']); archived=z['beam']
    scaled=lambda b:b[..., :,None]*b[..., None,:].conj()/TX_POWER
    check=dict(max_frame_wsr_difference=float(delta.max()),mean_frame_wsr_difference=float(delta.mean()),
            max_beam_projector_difference=float(np.max(abs(scaled(beams)-scaled(archived)))),
            mean_wsr_difference_from_registration=float(scores['updated']['mean_wsr_bit_s_hz']-ref['mean_wsr']))
    output=folder/f'{role}.npz';save_npz(output,protocol_id=PROTOCOL_ID,**data)
    write_json(folder/f'{role}.json',dict(role=role,spec_sha256=fingerprint(spec),inputs_sha256=source_hash,
            beam_file_sha256=file_digest(output),frames=len(beams),**scores,archive_check=check))
    print(role,scores['updated']['mean_wsr_bit_s_hz'],check,flush=True)


def reuse_candidate_replay(spec,from_control):
    """Carry forward an unchanged candidate's original raw-history replay across a control replacement."""
    before=specification(spec['candidate'],prior_control=from_control)
    if spec['method']!=before['method'] or spec['control_name']==from_control:
        raise ValueError('Reuse requires the identical model and a different same-K control')
    root=DRY/spec['candidate'];src=root/from_control
    if not src.exists():src=root  # First raw-CSI replay predates control-qualified run folders.
    dest=root/spec['control_name'];dest.mkdir(parents=True,exist_ok=True)
    current=fingerprint(manifest(spec))
    for seed in SEEDS:
        role=str(seed); rec=read(src/f'{role}.json'); raw=src/f'{role}.npz'
        if (rec['role']!=role or rec['spec_sha256']!=fingerprint(before) or rec['frames']!=624 or
            file_digest(raw)!=rec['beam_file_sha256'] or before['dev_reference'][role]!=spec['dev_reference'][role]):
            raise ValueError('Original raw replay or candidate registration changed')
        archive=spec['dev_reference'][role]
        with np.load(raw) as replay,np.load(ROOT/archive['path']) as gold:
            for key in ('map_id','route','beam','wsr'):
                np.testing.assert_array_equal(replay[key],gold[key])
            np.testing.assert_array_equal(replay['frame'],gold['frame' if 'frame' in gold else 'send_frame'])
        shutil.copyfile(raw,dest/f'{role}.npz')
        origin=dict(source=(src/f'{role}.json').relative_to(ROOT).as_posix(),source_sha256=file_digest(src/f'{role}.json'),
                    prior_inputs_sha256=rec['inputs_sha256'],prior_spec_sha256=rec['spec_sha256'],
                    verification='Same candidate checkpoint and ranker registration. Prior raw-CSI replay beam and frame WSR exactly equal frozen candidate archive.')
        write_json(dest/f'{role}.json',dict(rec,origin=origin,spec_sha256=fingerprint(spec),inputs_sha256=current))


def dev_document(spec):
    frozen=manifest(spec);source_hash=fingerprint(frozen);folder=DRY/spec['candidate']/spec['control_name'];replays={}
    roles={};routes=load_routes('dev')
    for role in ROLES:
        rec=read(folder/f'{role}.json');raw=folder/f'{role}.npz'
        if (rec['role']!=role or rec['frames']!=624 or rec['inputs_sha256']!=source_hash or
            rec['spec_sha256']!=fingerprint(spec) or rec['beam_file_sha256']!=file_digest(raw)):
            raise ValueError(f'Stale or incomplete development replay {role}')
        check=rec['archive_check']
        # Enforce frame-level agreement in addition to the rounded aggregate.
        if check['max_frame_wsr_difference']>.02 or abs(check['mean_wsr_difference_from_registration'])>.0005:
            raise ValueError(f'Development replay does not reproduce the registered decisions {role}: {check}')
        with np.load(raw,allow_pickle=False) as z:
            data,recomputed=summarize(routes,z['beam'])
            for key in ('map_id','route','frame','wsr','first_wsr'):
                np.testing.assert_array_equal(z[key],data[key])
        if recomputed['updated']!=rec['updated'] or recomputed['first']!=rec['first']:
            raise ValueError(f'Changed development scores for {role}')
        if 'origin' in rec and file_digest(ROOT/rec['origin']['source'])!=rec['origin']['source_sha256']:
            raise ValueError('Original raw-CSI replay record changed')
        replays[role]={'path':raw.relative_to(ROOT).as_posix(),'sha256':rec['beam_file_sha256'],
                       'record':file_digest(folder/f'{role}.json')}
        roles[role]=rec
    baseline=roles['control']['updated']['map_wsr']
    paired=paired_maps([roles[str(s)]['updated']['map_wsr'] for s in SEEDS],baseline)
    gate=paired['ci95'][0]>0 and all(z>paired['baseline'] for z in paired['seed_means'])
    review=read(ROOT/BASE/'dev-review.json')
    population=[(name,row) for name,row in review['groups'].items() if row['seeds_evaluated']==list(SEEDS)
                and row['arguments'].get('context','lfm')=='lfm']
    winner=min(population,key=lambda v:(-v[1]['comparison']['model'],v[1]['k'],
                         v[1]['arguments'].get('adapter','frozen')!='frozen',v[0]))[0]
    return dict(format_version=1,spec=spec,inputs=frozen,development_replays=replays,development_paired=paired,
                selected_by_three_seed_development_wsr=winner,selection_table_sha256=file_digest(ROOT/BASE/'dev-review.json'),
                passed_development_gate=bool(gate),formal_target={'minimum_gain_pct':3.,'strict_positive_lower_95':True},
                formal_statistics='Average model seeds within map. Paired whole-map 50,000 draws separately within each registered family.')


def exclusive_bytes(path,payload):
    """Install a complete file atomically without replacing an existing result."""
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(dir=path.parent,prefix='.pending-')
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(payload);f.flush();os.fsync(f.fileno())
        os.link(temp,path)
    finally:
        Path(temp).unlink(missing_ok=True)


def serialized(record):
    return (json.dumps(record,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def create_lock(spec,expected_development_sha):
    doc=dev_document(spec)
    if (not doc['passed_development_gate'] or doc['selected_by_three_seed_development_wsr']!=spec['candidate'] or
        fingerprint(doc)!=expected_development_sha):
        raise ValueError('Development gate or named reviewed document fingerprint differs')
    lock=FORMAL/'lock.json'
    exclusive_bytes(lock,serialized(doc))
    print(f'Lock SHA-256 {file_digest(lock)}',flush=True)


def strata_from_registration(rows,maps):
    strata={}
    for item in rows:
        family=item['family'];key=str(item['map'])
        if not family or (key in strata and strata[key]!=family):raise ValueError('Invalid scenario registration')
        strata[key]=family
    if set(strata)!=set(maps) or sorted([list(strata.values()).count(v) for v in set(strata.values())])!=[6,6]:
        raise ValueError('Confirmation requires two registered families of six maps')
    return strata


def formal_route(row,cohort):
    path=data_path(ROOT/row['path'])
    if file_digest(path)!=row['sha256']:raise ValueError('Registered channel archive checksum mismatch')
    with np.load(path,allow_pickle=False) as d:
        h=d['h']; frames=np.arange(cohort.first_frame,cohort.last_frame+1)
        if (int(d['map_id'])!=row['map'] or int(d['route'])!=row['route'] or str(d['geometry_sha256'])!=row['geometry_sha256']
            or float(d['power_w'])!=TX_POWER or h.shape!=(len(d['time']),8,8,4) or not np.iscomplexobj(h) or not np.isfinite(h).all()):
            raise ValueError('Formal physical route differs from registration')
        if 'axes' in d.files:np.testing.assert_array_equal(d['axes'],['time','rx','tx','tx_port'])
        np.testing.assert_allclose(d['time'],np.arange(len(h))*cohort.frame_seconds,rtol=0,atol=1e-7)
        w=d['weights'];n=float(d['noise_w'])
        if w.shape!=(8,) or not np.isfinite(w).all() or (w<0).any() or not np.isfinite(n) or n<=0 or frames[-1]>=len(h):
            raise ValueError('Invalid formal weights, noise or frame range')
        return Route(row['map'],row['route'],h,w,n,frames)


def load_route_result(path,lock_hash,role,r):
    with np.load(path,allow_pickle=False) as z:
        if (str(z['lock_sha256'])!=lock_hash or str(z['role'])!=role or int(z['map_id'])!=r.map_id or int(z['route'])!=r.route_id):
            raise ValueError('An existing route result belongs to a different lock')
        np.testing.assert_array_equal(z['frame'],r.frames)
        beam=z['beam']
        if str(z['beam_sha256'])!=hashlib.sha256(beam.tobytes()).hexdigest():raise ValueError('Changed committed beam')
        return beam


def execute(lock_hash):
    lock=FORMAL/'lock.json'
    if file_digest(lock)!=lock_hash:raise ValueError('Named lock does not match the unique formal lock')
    doc=read(lock);spec=doc['spec']
    if not doc['passed_development_gate'] or manifest(spec)!=doc['inputs']:
        raise ValueError('Frozen inputs changed since registration')
    for role,meta in doc['development_replays'].items():
        ref=ROOT/meta['path']
        if file_digest(ref)!=meta['sha256'] or file_digest(ref.with_suffix('.json'))!=meta['record']:
            raise ValueError(f'Development replay changed after lock: {role}')
    final=FORMAL/'result.json'
    if final.exists():
        finished=read(final)
        if finished['lock_sha256']!=lock_hash or len(finished['route_hashes'])!=48:raise ValueError('Different or incomplete completed lock')
        for rel,sha in finished['route_hashes'].items():
            if file_digest(FORMAL/rel)!=sha:raise ValueError('Committed route output changed after completion')
        print('Already complete',flush=True);return
    # This is the first operation that can touch a formal raw channel archive.
    cohort=panel('holdout');rows=read(ROOT/'protocol/splits.json')['holdout']
    if cohort.scored_frames!=1428 or len(rows)!=12:raise ValueError('Changed confirmation panel')
    strata=strata_from_registration(rows,{str(row['map']) for row in rows})
    routes=[formal_route(row,cohort) for row in rows]
    scores={};receipts={}
    for role in ROLES:
        model=None;arrays=[]
        for r in routes:
            archive=FORMAL/'routes'/role/f'{r.map_id}-{r.route_id}.npz'
            if not archive.exists():
                if model is None:model=policy(spec,role)
                w=np.ascontiguousarray(route_beams(r,spec,role,model));buf=io.BytesIO()
                np.savez_compressed(buf,lock_sha256=lock_hash,role=role,map_id=r.map_id,route=r.route_id,frame=r.frames,
                                  beam=w,beam_sha256=hashlib.sha256(w.tobytes()).hexdigest())
                try:exclusive_bytes(archive,buf.getvalue())
                except FileExistsError:pass
            arrays.append(load_route_result(archive,lock_hash,role,r));receipts[archive.relative_to(FORMAL).as_posix()]=file_digest(archive)
        _,scores[role]=summarize(routes,np.concatenate(arrays))
        del model;torch.cuda.empty_cache()
    paired=paired_maps([scores[str(s)]['updated']['map_wsr'] for s in SEEDS],scores['control']['updated']['map_wsr'],strata)
    out=dict(protocol=PROTOCOL_ID,lock_sha256=lock_hash,frames=1428,maps=12,strata=strata,methods=scores,paired=paired,
             achieved=bool(paired['gain_pct']>=3 and paired['ci95'][0]>0),route_hashes=receipts)
    if file_digest(lock)!=lock_hash or manifest(spec)!=doc['inputs']:raise ValueError('Frozen inputs changed during inference')
    try:exclusive_bytes(final,serialized(out))
    except FileExistsError:
        if read(final)!=out:raise ValueError('Conflicting final score for this lock')
    print(paired,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);subs=parser.add_subparsers(dest='action',required=True)
    for name in ('replay','review','lock'):
        p=subs.add_parser(name);p.add_argument('--candidate',default=DEFAULT)
        if name=='replay':p.add_argument('--role',choices=ROLES,required=True)
        if name=='lock':p.add_argument('--reviewed-development-sha256',required=True)
    p=subs.add_parser('evaluate');p.add_argument('--lock-sha256',required=True)
    p.add_argument('--execute-registered-holdout',action='store_true',required=True)
    p=subs.add_parser('reuse-candidate');p.add_argument('--candidate',default=DEFAULT);p.add_argument('--from-control',required=True)
    p=subs.add_parser('bind-control');p.add_argument('--candidate',default=DEFAULT)
    a=parser.parse_args()
    if a.action=='evaluate':return execute(a.lock_sha256)
    spec=specification(a.candidate)
    if a.action=='bind-control':
        from .confirmation_control import bind
        return bind(spec)
    if a.action=='reuse-candidate':return reuse_candidate_replay(spec,a.from_control)
    if a.action=='replay':return dry_role(spec,a.role)
    if a.action=='lock':return create_lock(spec,a.reviewed_development_sha256)
    doc=dev_document(spec);folder=DRY/spec['candidate']/spec['control_name'];write_json(folder/'review.json',doc)
    print('Development review',fingerprint(doc),doc['passed_development_gate'],doc['development_paired'],flush=True)


if __name__=='__main__':main()
