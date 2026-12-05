from pathlib import Path
import json, hashlib, shutil, subprocess, tarfile, struct, sys, difflib, platform, os
ROOT=Path(__file__).resolve().parent
SOURCE=Path(os.environ['CRC_DATA_DIR']).resolve()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hbytes(b):return hashlib.sha256(b).hexdigest()
def write(p,o):p.write_text(json.dumps(o,indent=2,allow_nan=False))

def main():
    assert not (ROOT/'input_manifest.json').exists(),'Inputs already frozen'
    code=ROOT/'code'; data=ROOT/'data'
    data.mkdir(exist_ok=True)
    provenance=json.loads((ROOT/'normalization_provenance.json').read_text())
    sys.path.insert(0,str(code))
    import numpy as np
    import pandas as pd
    import stage1 as S1
    source=SOURCE; meta=json.loads((source/'meta.json').read_text()); U=meta['n_users']
    pairs=S1.build_pairs(pd.read_parquet(source/'log.parquet'))
    assert len(pairs[0])+len(pairs[1])==421633 and len(pairs[2])==206168
    train=np.concatenate([pairs[0],pairs[1]]); test=pairs[2]
    items=np.unique(np.concatenate([train[:,1:3].ravel(),test[:,1:3].ravel()]))
    for name,P in [('train',train),('test',test)]:
        Q=P.copy(); Q[:,1:3]=np.searchsorted(items,Q[:,1:3]); np.save(data/f'{name}.npy',Q)
    np.save(data/'item_ids.npy',items)
    f=np.load(source/'features.npz')
    features={m:f['F_'+m][items].astype(np.float32) for m in ['tag','music','meta']}
    assert all(np.isfinite(v).all() for v in features.values())
    np.savez(data/'features.npz',**features)
    # Preserve the historical activity rule, including zero-training users in group 0.
    pc=pd.Series(train[:,0]).value_counts(); activity=np.zeros(U,dtype=int)
    activity[pc.index.values]=pd.qcut(pc.rank(method='first'),10,labels=False).values
    counts=np.bincount(train[:,0],minlength=U)
    np.save(data/'activity.npy',activity); np.save(data/'train_pair_counts.npy',counts)
    for seed in range(5):
        rng=np.random.RandomState(777+seed); draws=[]
        for _ in range(20):
            perm=np.arange(U)
            for dec in np.unique(activity):
                ids=np.where(activity==dec)[0]; perm[ids]=ids[rng.permutation(len(ids))]
            np.testing.assert_array_equal(activity,activity[perm]); draws.append(perm)
        np.save(data/f'permutations_s{seed}.npy',np.array(draws))
    edges=np.stack([train[:,0],train[:,1]],axis=1)
    manifest={'status':'frozen','source':{n:{'path':str(source/n),'sha256':sha(source/n)} for n in ['features.npz','log.parquet','meta.json']},
        'n_users':U,'n_items':len(items),'train_pairs':len(train),'test_pairs':len(test),
        'directed_adjacency_entries_before_coalescing':2*len(train),'unique_user_winner_edges':len(np.unique(edges,axis=0)),
        'n_training_users':int((counts>0).sum()),'n_no_training_users':int((counts==0).sum()),
        'graph':'Two-hop symmetric normalization; original pair-winner multigraph preserved, no deduplication.',
        'permutation':'Historical pd.value_counts/rank(first)/qcut deciles; zero-training users remain group 0; RNG777+seed.',
        'plan':{'heads':['BPR','GM','ATT','MWN'],'seeds':list(range(5)),'epochs':15,'batch_size':8192,'dimension':64,'lr':.01,'wd':1e-6,'shuffle_per_head_seed':20,'fits':20,'shuffle_evaluations':200,'metrics':['PairAcc']},
        'data_files':{p.name:sha(p) for p in data.iterdir()},'provenance':provenance,
        'runtime':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__}}
    write(ROOT/'input_manifest.json',manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k not in ['source','data_files']},indent=2))
if __name__=='__main__':main()
