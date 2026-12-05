"""Summarize archived dose, capacity and permutation checks without training."""
from pathlib import Path
import argparse, json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
EXTRA=ROOT/'results/crc2027/legacy_additions'
def read(p):return json.loads(p.read_text())
def files(p):return [read(f) for f in sorted(p.glob('stage5_seed*.json')) if '_implant' not in f.name]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=ROOT/'build/crc2027')
    out=p.parse_args().output_dir.resolve()
    assert not out.is_relative_to(ROOT/'results'),'Do not overwrite archived results'
    report={'dose':{},'GMc':{},'permutations':{}}
    for tag,path in [('27K',EXTRA/'work_dose27k'),('TSV',ROOT/'results/work_tsv')]:
        ds=sorted([read(f) for f in path.glob('*implant*.json')],key=lambda d:d['implant'])
        assert len(ds)==4
        report['dose'][tag]=[{'strength':d['implant'],'seed':d['args']['seed'],
            'capture_auroc':d['capture_auroc']['PUM'] if isinstance(d['capture_auroc'],dict) else d['capture_auroc'],
            'real_minus_shuffle_pp':100*(d['metrics']['PUM-real']['pair_acc']-d['metrics']['PUM-shuf']['pair_acc'])} for d in ds]
    for tag,path in [('TSV',EXTRA/'work_tsv'),('27K',ROOT/'results/work_27k'),('ML',ROOT/'results/phase3_microlens_gmc_backup')]:
        ds=files(path);assert len(ds)==5
        report['GMc'][tag]={}
        for metric in ['pair_acc','ndcg','recall']:
            values=[100*(d['metrics']['GMc'][metric]-d['metrics']['GM'][metric]) for d in ds]
            report['GMc'][tag][metric]={'per_seed_pp':values,'mean_pp':float(np.mean(values))}
    base={d['args']['seed']:d for d in files(ROOT/'results/phase3_tsv_backup')}
    for d in files(EXTRA/'work_nperm'):
        seed=d['args']['seed'];b=base[seed];assert b['args'].get('n_perm',5)==5 and d['args']['n_perm']==20
        # Real scores must agree before attributing a difference to permutation count.
        for head in ['PUM','ATT','MWN','GUIDER','ATTd','MWNd']:
            for metric in ['pair_acc','ndcg','recall']:
                np.testing.assert_allclose(d['metrics'][head+'-real'][metric],b['metrics'][head+'-real'][metric],atol=1e-7,rtol=1e-6)
        report['permutations'][seed]={h:100*(d['metrics'][h+'-shuf']['pair_acc']-b['metrics'][h+'-shuf']['pair_acc']) for h in ['PUM','ATT','MWN','GUIDER','ATTd','MWNd']}
    report['permutation_pairacc_max_abs_change_pp']=max(abs(v) for d in report['permutations'].values() for v in d.values())
    report['permutation_pairacc_mean_change_pp']={h:float(np.mean([d[h] for d in report['permutations'].values()])) for h in ['PUM','ATT','MWN','GUIDER','ATTd','MWNd']}
    report['permutation_pairacc_max_abs_mean_change_pp']=max(abs(v) for v in report['permutation_pairacc_mean_change_pp'].values())
    out.mkdir(parents=True,exist_ok=True);(out/'archived_additions.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
