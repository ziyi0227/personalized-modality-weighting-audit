"""Freeze one TSV pair pool and the prespecified N/H/Z generating conditions."""
from pathlib import Path
import sys, os, json, hashlib, platform
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
import numpy as np
import pandas as pd
import stage1 as S1
SOURCE=Path(os.environ['CRC_DATA_DIR']).resolve()

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    assert not (ROOT/'generation_manifest.json').exists(),'Generation already frozen'
    out=ROOT/'data'; out.mkdir(exist_ok=True)
    meta=json.loads((SOURCE/'meta.json').read_text()); n_users=meta['n_users']
    inputs={n:{'path':str(SOURCE/n),'sha256':sha(SOURCE/n)} for n in ['features.npz','log.parquet','meta.json']}
    f=np.load(SOURCE/'features.npz')
    channels={m:f['F_'+m] for m in ['tag','music','meta']}
    assert all(np.isfinite(x).all() for x in channels.values())
    pairs=S1.build_pairs(pd.read_parquet(SOURCE/'log.parquet'))
    assert len(pairs[0])+len(pairs[1])==421633 and len(pairs[2])==206168
    all_items=np.unique(np.concatenate([p[:,1:3].ravel() for p in pairs.values()]))
    train_items=np.unique(np.concatenate([pairs[e][:,1:3].ravel() for e in [0,1]]))
    np.save(out/'item_ids.npy',all_items); np.save(out/'oracle_train_item_ids.npy',train_items)
    rng=np.random.RandomState(7000); order=rng.permutation(n_users)
    driver=np.ones(n_users,dtype=np.int64); driver[order[:n_users//2]]=0
    np.save(out/'driver.npy',driver)
    rng=np.random.RandomState(8000); raw={}; scaled={}; scales={}; vectors={}
    for m,F in channels.items():
        vectors[m]=rng.randn(F.shape[1]).astype(np.float32)
        raw[m]=F@vectors[m]
        mu=float(raw[m][train_items].astype(np.float64).mean())
        sd=float(raw[m][train_items].astype(np.float64).std(ddof=0))
        assert np.isfinite(sd),(m,'nonfinite oracle')
        if m in ['tag','music']:assert sd>1e-12,(m,'degenerate oracle')
        scales[m]={'mean':mu,'std_ddof0':sd}
        scaled[m]=(raw[m].astype(np.float64)-mu)/sd if sd>1e-12 else np.zeros_like(raw[m],dtype=np.float64)
    np.savez(out/'oracle_vectors.npz',**vectors)
    np.savez(out/'oracle_scores.npz',**{'raw_'+m:x for m,x in raw.items()},**{'scaled_'+m:x for m,x in scaled.items()})
    np.savez(out/'features.npz',**{m:F[all_items].astype(np.float32) for m,F in channels.items()})
    shared=.5*scaled['tag']+.5*scaled['music']; reports={}; train_users=[]
    for e,P in pairs.items():
        np.save(out/f'original_env{e}.npy',P)
        u,vi,vj=P.T
        d0=scaled['tag'][vi]-scaled['tag'][vj]; d1=scaled['music'][vi]-scaled['music'][vj]
        dh=np.where(driver[u]==0,d0,d1); dz=shared[vi]-shared[vj]
        keep=(np.abs(dh)>1e-8)&(np.abs(dz)>1e-8)
        assert keep.any() and np.any(d0*d1<0),'Degenerate pair pool or identical modality rankings'
        ids=np.flatnonzero(keep); np.save(out/f'pair_ids_env{e}.npy',ids)
        np.save(out/f'excluded_pair_ids_env{e}.npy',np.flatnonzero(~keep))
        Q=P[keep].copy(); U=Q[:,0]
        if e<2:train_users.append(U)
        for condition,direction in [('N',np.ones(len(P))),('H',dh),('Z',dz)]:
            C=Q.copy(); swap=direction[keep]<0
            C[swap,1],C[swap,2]=Q[swap,2],Q[swap,1]
            assert np.array_equal(np.sort(C[:,1:3],axis=1),np.sort(Q[:,1:3],axis=1))
            if condition=='N':assert np.array_equal(C,Q)
            if condition=='H':
                oracle_diff=np.where(driver[C[:,0]]==0,scaled['tag'][C[:,1]]-scaled['tag'][C[:,2]],scaled['music'][C[:,1]]-scaled['music'][C[:,2]])
                assert (oracle_diff>1e-8).all()
            if condition=='Z':assert (shared[C[:,1]]-shared[C[:,2]]>1e-8).all()
            C[:,1:3]=np.searchsorted(all_items,C[:,1:3])
            np.save(out/f'{condition}_env{e}.npy',C)
        reports[str(e)]={'original':len(P),'retained':int(keep.sum()),'excluded':int((~keep).sum()),
            'H_flip_fraction':float((dh[keep]<0).mean()),'Z_flip_fraction':float((dz[keep]<0).mean()),
            'modality_conflict_fraction':float((d0[keep]*d1[keep]<0).mean()),'H_Z_direction_agreement':float(((dh[keep]>0)==(dz[keep]>0)).mean())}
    counts=np.bincount(np.concatenate(train_users),minlength=n_users)
    seen=np.where(counts>0)[0]; sorted_users=seen[np.lexsort((seen,counts[seen]))]
    activity=np.full(n_users,-1,dtype=np.int64)
    for dec,ids in enumerate(np.array_split(sorted_users,10)):activity[ids]=dec
    np.save(out/'train_pair_counts.npy',counts); np.save(out/'activity.npy',activity)
    for seed in range(5):
        rng=np.random.RandomState(777+seed); draws=[]
        for _ in range(20):
            perm=np.arange(n_users)
            for dec in np.unique(activity):
                ids=np.where(activity==dec)[0]; perm[ids]=ids[rng.permutation(len(ids))]
            assert np.array_equal(activity[perm],activity); assert np.array_equal(np.sort(perm),np.arange(n_users))
            draws.append(perm)
        np.save(out/f'permutations_s{seed}.npy',np.stack(draws))
    assert (driver[seen]==0).any() and (driver[seen]==1).any()
    manifest={'status':'frozen','generation_seed':0,'driver_rng_seed':7000,'oracle_rng_seed':8000,'train_seeds':list(range(5)),
        'source':inputs,'source_code':{p.name:sha(p) for p in (ROOT/'code').glob('*.py')},'n_users':n_users,'n_items':len(all_items),
        'modality_order':['tag','music','meta'],'original_meta':meta,'oracle_standardization_train_items':len(train_items),'scales':scales,
        'tie_threshold':1e-8,'conditions':{'N':'natural observed directions','H':'fixed user driver tag or music, alpha=1','Z':'shared 0.5 tag + 0.5 music standardized oracle, meta=0'},
        'envs':reports,'n_training_users':len(seen),'n_no_training_users':int((counts==0).sum()),'null_meaning':'Shared generating mixture, not absence of all user effects',
        'data_files':{p.name:sha(p) for p in out.iterdir() if p.is_file()},'runtime':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__}}
    (ROOT/'generation_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({k:v for k,v in manifest.items() if k not in ['data_files','source','source_code','scales']},indent=2))

if __name__=='__main__':main()
