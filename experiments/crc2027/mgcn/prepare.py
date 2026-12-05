"""Prepare an isolated, traceable MGCN experiment; never starts training."""
from pathlib import Path
import hashlib, json, subprocess, shutil, sys, platform, difflib, os

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ['CRC_DATA_DIR']).resolve()
COMMIT = 'c187ee85b68a3275c97ce730361940db11690072'

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()

def main():
    assert subprocess.check_output(['git','-C',str(ROOT/'upstream'),'rev-parse','HEAD'],text=True).strip()==COMMIT
    assert not subprocess.check_output(['git','-C',str(ROOT/'upstream'),'status','--porcelain'],text=True).strip()
    source = ROOT/'upstream'/'src'; target = ROOT/'code'
    if not target.exists(): shutil.copytree(source, target)
    changes = {
        'utils/utils.py': [('    from torch_scatter import scatter_add\n',''),
            ('    deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)',
             '    deg = torch.zeros(num_nodes, dtype=edge_weight.dtype, device=edge_weight.device).index_add_(0, row, edge_weight)')],
        'utils/metrics.py': [('np.float)', 'float)')],
        'models/mgcn.py': [('image_adj.cuda()', 'image_adj.to(self.device)'),('text_adj.cuda()', 'text_adj.to(self.device)')],
    }
    diffs=[]
    for file, replacements in changes.items():
        original=(source/file).read_text(); updated=original
        for old,new in replacements:
            assert old in updated, (file,old)
            updated=updated.replace(old,new)
        (target/file).write_text(updated)
        diffs.extend(difflib.unified_diff(original.splitlines(True),updated.splitlines(True),fromfile='upstream/'+file,tofile='code/'+file))
    (ROOT/'compatibility.patch').write_text(''.join(diffs))
    import numpy as np, pandas as pd, torch, scipy
    files={n:{'path':str(SOURCE/n),'sha256':digest(SOURCE/n),'bytes':(SOURCE/n).stat().st_size} for n in ['baby.inter','image_feat.npy','text_feat.npy']}
    cache_key=hashlib.sha256(json.dumps({'files':files,'K':10,'graph':'author_sym_row_degree_native_index_add_v1','torch':torch.__version__},sort_keys=True).encode()).hexdigest()[:20]
    inputs=ROOT/'inputs'/cache_key/'baby'; inputs.mkdir(parents=True,exist_ok=True)
    for n in files:
        link=inputs/n
        if not link.exists(): link.symlink_to(SOURCE/n)
        assert link.resolve()==(SOURCE/n).resolve()
    df=pd.read_csv(SOURCE/'baby.inter',sep='\t')
    assert len(df)==160792 and df.userID.nunique()==19445 and df.itemID.nunique()==7050
    assert int(df.userID.min())==0 and int(df.userID.max())==19444
    assert int(df.itemID.min())==0 and int(df.itemID.max())==7049
    assert df[['userID','itemID']].duplicated().sum()==0
    assert df.x_label.value_counts().sort_index().tolist()==[118551,20559,21682]
    train_users=set(df.loc[df.x_label==0,'userID'])
    splits={}
    for split in range(3):
        raw=df[df.x_label==split]; filtered=raw if split==0 else raw[raw.userID.isin(train_users)]
        splits[str(split)]={'raw_rows':len(raw),'rows':len(filtered),'users':filtered.userID.nunique(),'items':filtered.itemID.nunique(),'removed_cold_rows':len(raw)-len(filtered)}
    features={}
    for name in ['image_feat.npy','text_feat.npy']:
        a=np.load(SOURCE/name,mmap_mode='r'); assert a.shape[0]==7050 and np.isfinite(a).all()
        assert (np.linalg.norm(a,axis=1)>0).all()
        features[name]={'shape':list(a.shape),'dtype':str(a.dtype),'finite':True,'zero_rows':0}
    manifest={'upstream_commit':COMMIT,'dataset_source':'Existing FREEDOM released Baby package; not byte-verified against MGCN author download',
        'data_path':str(inputs.parent)+'/', 'files':files,'splits':splits,'features':features,'cache_key':cache_key,
        'runtime':{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'torch':torch.__version__,'scipy':scipy.__version__},
        'plan':{'tuning_seed':100,'cl_candidates':[0.001,0.01,0.1],'formal_seeds':[0,1,2,3,4],'permutations':20,'fit_count':16,
        'validation_metric':'Recall@20, author 4-decimal precision','test_mask':'train positives only','fuser_scope':'user common weights and both preference vector gates','new_global_parameters':130,
        'report_metrics':['Recall@20','NDCG@20'],'result_direction_requirement':None}}
    (ROOT/'input_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({'prepared':str(ROOT),'splits':splits,'features':features,'cache_key':cache_key},indent=2))

if __name__=='__main__': main()
