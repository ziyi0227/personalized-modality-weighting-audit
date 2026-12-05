"""Verify saved scalar results against the CRC; never trains or rewrites results."""
from pathlib import Path
import argparse, csv, hashlib, json
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
HEADS = ['PUM','ATT','MWN','GUIDER','ATTd','MWNd']
SOURCES = {'TSV':'phase3_tsv_backup','27K':'phase3_27k_prewGMc_backup',
           'ML':'phase3_microlens_backup','AB':'phase3_amazon_baby_backup'}

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def close(a,b): np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-9)
def bh(ps):
    ps=np.asarray(ps); order=np.argsort(ps); q=np.empty(len(ps)); prev=1.
    for j in range(len(ps)-1,-1,-1):
        i=order[j]; prev=min(prev,float(ps[i])*len(ps)/(j+1)); q[i]=prev
    return q
def stars(p): return 3 if p<.001 else 2 if p<.01 else 1 if p<.05 else 0
def paired(a,b):
    d=a-b
    return float(d.mean()), 1. if np.allclose(d,0) else float(stats.ttest_rel(a,b).pvalue)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'build/crc2027')
    args=parser.parse_args(); out=args.output_dir.resolve()
    assert not out.is_relative_to(ROOT/'results'), 'Do not write into published results'
    legacy=read(ROOT/'docs/legacy_manifest.json')
    preserved=[p for p in legacy if p.startswith('results/') or p in ['stage1.py','stage2.py','stage3.py','stage4.py','stage5_lgcn.py']]
    for p in preserved: assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==legacy[p],p
    data={tag:[read(f) for f in sorted((ROOT/'results'/name).glob('stage5_seed*.json'))] for tag,name in SOURCES.items()}
    assert all(len(ds)==5 for ds in data.values())
    def arr(tag,key,m):return np.array([d['metrics'][key][m] for d in data[tag]])
    cells={}
    for tag in ['TSV','27K','ML']:
        for m in ['pair_acc','ndcg','recall']:
            gain,p=paired(arr(tag,'GM',m),arr(tag,'BPR',m))
            cells[2,tag,m]=(round(100*gain,2),stars(p))
            contrasts=[paired(arr(tag,h+'-real',m),arr(tag,'GM',m)) for h in HEADS]
            for h,(d,_),q in zip(HEADS,contrasts,bh([v[1] for v in contrasts])):
                cells[3,h,tag+'/'+m]=(round(100*d,2),stars(q))
        gain=paired(arr(tag,'GM','pair_acc'),arr(tag,'BPR','pair_acc'))[0]
        contrasts=[paired(arr(tag,h+'-real','pair_acc'),arr(tag,h+'-shuf','pair_acc')) for h in HEADS]
        for h,(d,_),q in zip(HEADS,contrasts,bh([v[1] for v in contrasts])):
            cells[4,h,tag+'/pp']=(round(100*d,2),stars(q))
            cells[4,h,tag+'/%gain']=(round(100*d/gain,1),0)
    expected=read(ROOT/'docs/crc2027_expected_cells.json')['cells']
    for c in expected:
        key=c['table'],c['row'],c['column']
        assert cells[key]==(c['expected'],c['expected_stars']),(key,cells[key],c)
    assert len(cells)==len(expected)==99

    reports={}; fits=permutations=0
    for kind,group in [('mgcn','metric'),('implant','condition'),('lightgcn','head')]:
        folder=ROOT/'results/crc2027'/kind; summary=read(folder/'final_summary.json')
        with (folder/'final_per_seed.csv').open(newline='') as f:rows=list(csv.DictReader(f))
        jobs=[read(f) for f in sorted((folder/'jobs').glob('*/result.json'))]
        assert len(jobs)==summary['fits']; fits+=len(jobs)
        permutations+=sum(len(j.get('shuffle',[])) for j in jobs)
        for r in rows:
            seed=int(r['seed'])
            if kind=='mgcn':
                real=next(j for j in jobs if j['phase']=='formal' and j['arm']=='real' and j['seed']==seed)
                base=next(j for j in jobs if j['phase']=='formal' and j['arm']=='global' and j['seed']==seed)
                rv=real['test']['raw'][r['metric']]; bv=base['test']['raw'][r['metric']]
                sv=np.mean([j['raw'][r['metric']] for j in real['shuffle']])
                close([rv,bv,sv],[float(r[k]) for k in ['real','global','shuffle_mean']])
            else:
                arm='PUM' if kind=='implant' else r['head']
                candidates=[j for j in jobs if j['seed']==seed and (kind!='implant' or j['condition']==r['condition'])]
                real=next(j for j in candidates if j['arm']==arm)
                base=next(j for j in candidates if j['arm']=='GM')
                rv=real['real']['pair_acc']; bv=base['real']['pair_acc']
                sv=np.mean([j['pair_acc'] for j in real['shuffle']])
                close([rv,bv,sv],[float(r[k]) for k in ['PUM_real' if kind=='implant' else 'real','GM','shuffle_mean']])
                if kind=='implant' and r['condition']=='H':
                    close(real['capture_auroc'],float(r['capture_auroc']))
            close(100*(rv-bv),float(r['real_minus_global_pp' if kind=='mgcn' else 'real_minus_GM_pp']))
            close(100*(rv-sv),float(r['real_minus_shuffle_pp']))
        tests=[]
        for t in summary['tests']:
            selected=sorted([r for r in rows if r[group]==t[group]],key=lambda r:int(r['seed']))
            assert [int(r['seed']) for r in selected]==list(range(5))
            vals=np.array([float(r[t['contrast']+'_pp']) for r in selected])
            mean=float(vals.mean()); sd=float(vals.std(ddof=1)); ci=stats.t.interval(.95,4,loc=mean,scale=sd/np.sqrt(5))
            p=float(stats.ttest_1samp(vals,0).pvalue)
            close(vals,t['values_pp']);close([mean,sd,p],[t['mean_pp'],t['sd_pp'],t['p_two_sided']]);close(ci,t['ci95_pp'])
            tests.append({group:t[group],'contrast':t['contrast'],'mean_pp':mean,'ci95_pp':list(ci),'p':p})
        for t,s,q in zip(tests,summary['tests'],bh([t['p'] for t in tests])):
            close(q,s[f'q_bh_{len(tests)}_tests']); t['q']=float(q)
        if kind=='mgcn':
            selection=read(folder/'validation_selection.json')
            for arm in ['real','global']:
                tune=sorted([j for j in jobs if j['arm']==arm and j['phase']=='tune'],key=lambda j:j['cl_loss'])
                assert len(tune)==3 and all(not j['test_accessed'] for j in tune)
                selected=max(tune,key=lambda j:j['best_validation']['author_rounded']['recall@20'])
                assert selected['cl_loss']==selection['selected'][arm]['cl_loss']==.001
        reports[kind]=tests
    assert fits==66 and permutations==600
    # Final overview uses KuaiRand; Figure 3(b) uses TSV. They are distinct controls.
    dose={}
    for name,folder in [('27K',ROOT/'results/crc2027/legacy_additions/work_dose27k'),('TSV',ROOT/'results/work_tsv')]:
        if not folder.exists():folder=ROOT/'results/work_tsv4implantdose'
        dose[name]=[read(f) for f in sorted(folder.glob('*implant*.json'))]
        assert len(dose[name])==4,(name,len(dose[name]))
    report={'status':'passed','legacy_result_files_unchanged':sum(p.startswith('results/') for p in preserved),
            'main_crc_cells_and_stars':len(cells),'new_contrasts':sum(map(len,reports.values())),
            'saved_jobs_checked':fits,'saved_shuffle_metrics_checked':permutations,'contrasts':reports,
            'scope':'Recomputed from saved job metrics and per-seed values; no training or per-example prediction replay.'}
    out.mkdir(parents=True,exist_ok=True);(out/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='contrasts'},indent=2))

if __name__=='__main__':main()
