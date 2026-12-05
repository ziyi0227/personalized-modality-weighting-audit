from pathlib import Path
import os,sys,json,subprocess,time,traceback,concurrent.futures,threading,fcntl,csv
ROOT=Path(__file__).resolve().parent; STOP=threading.Event()
def write(p,o):
    t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(o,indent=2,allow_nan=False)); t.replace(p)
def job(arm,seed,gpu):
    if STOP.is_set():raise RuntimeError('Stopped on prior failure')
    out=ROOT/'jobs'/f'{arm}_s{seed}'; out.mkdir(parents=True,exist_ok=True)
    assert not (out/'result.json').exists(),'Refuse duplicate completed fit'
    cmd=[sys.executable,'-u',str(ROOT/'experiment.py'),'run','--gpu',str(gpu),'--arm',arm,'--seed',str(seed)]
    with (out/'console.log').open('x') as log:
        p=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        write(out/'process.json',{'pid':p.pid,'command':cmd,'gpu':gpu,'started':time.time()})
        print(json.dumps({'started':out.name,'pid':p.pid,'gpu':gpu}),flush=True); rc=p.wait()
    if rc:
        STOP.set(); raise RuntimeError(f'{out.name} failed with code {rc}')
    r=json.loads((out/'result.json').read_text()); print(json.dumps({'completed':out.name,'seconds':r['elapsed_seconds']}),flush=True)
    return r
def lane(arms,seed,gpu):return [job(a,seed,gpu) for a in arms]
def summarize(results):
    import numpy as np
    from scipy import stats
    idx={(r['arm'],r['seed']):r for r in results}; rows=[]; tests=[]
    for arm in ['ATT','MWN']:
        for seed in range(5):
            r=idx[arm,seed]; g=idx['GM',seed]; b=idx['BPR',seed]
            assert r['common_initialization_sha256']==g['common_initialization_sha256']==b['common_initialization_sha256']
            assert len(r['shuffle'])==20
            real=r['real']['pair_acc']; gm=g['real']['pair_acc']; sh=float(np.mean([x['pair_acc'] for x in r['shuffle']]))
            rows.append({'head':arm,'seed':seed,'real':real,'GM':gm,'BPR':b['real']['pair_acc'],'shuffle_mean':sh,
                         'real_minus_GM_pp':100*(real-gm),'real_minus_shuffle_pp':100*(real-sh),'n_pairs':r['real']['n_pairs']})
        for contrast in ['real_minus_GM','real_minus_shuffle']:
            values=np.array([r[contrast+'_pp'] for r in rows if r['head']==arm]); mean=float(values.mean()); sd=float(values.std(ddof=1))
            half=float(stats.t.ppf(.975,4)*sd/np.sqrt(5)); p=float(stats.ttest_1samp(values,0).pvalue) if sd else (1. if mean==0 else 0.)
            tests.append({'head':arm,'contrast':contrast,'values_pp':values.tolist(),'mean_pp':mean,'sd_pp':sd,'ci95_pp':[mean-half,mean+half],'p_two_sided':p})
    qs=stats.false_discovery_control([r['p_two_sided'] for r in tests],method='bh')
    for r,q in zip(tests,qs):r['q_bh_4_tests']=float(q)
    write(ROOT/'final_summary.json',{'state':'completed','fits':20,'shuffle_evaluations':200,'training_seeds':list(range(5)),
         'tests':tests,'per_seed':rows,'scope':'Within this corrected two-layer LightGCN multigraph backbone; not a backbone-by-head interaction test.',
         'GM_minus_BPR_pp':[100*(idx['GM',s]['real']['pair_acc']-idx['BPR',s]['real']['pair_acc']) for s in range(5)]})
    with (ROOT/'final_per_seed.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def main():
    gpus=[int(x) for x in os.environ['CRC_GPUS'].split(',')]
    assert len(gpus)==2 and gpus[0]!=gpus[1], 'Set CRC_GPUS to two distinct GPU IDs'
    lock=(ROOT/'queue.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert json.loads((ROOT/'preflight'/'report.json').read_text())['state']=='passed'
    start=time.time(); results=[]
    for seed in range(5):
        write(ROOT/'queue_status.json',{'state':'running','pid':os.getpid(),'started':start,'seed_in_progress':seed,'completed_fits':len(results),'planned_fits':20,'gpus':gpus})
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fs=[pool.submit(lane,['BPR','ATT'],seed,gpus[0]),pool.submit(lane,['GM','MWN'],seed,gpus[1])]
            for f in fs:results.extend(f.result())
    summarize(results)
    write(ROOT/'queue_status.json',{'state':'completed','pid':os.getpid(),'started':start,'finished':time.time(),'completed_fits':20,'shuffle_evaluations':200})
if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(ROOT/'queue_status.json',{'state':'failed','pid':os.getpid(),'error':repr(e),'traceback':traceback.format_exc()}); raise
