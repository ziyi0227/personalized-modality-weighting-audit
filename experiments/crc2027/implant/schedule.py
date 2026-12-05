from pathlib import Path
import os,sys,json,subprocess,time,traceback,concurrent.futures,threading,fcntl,csv
ROOT=Path(__file__).resolve().parent
STOP=threading.Event()
def write(p,obj):
    temp=p.with_suffix(p.suffix+'.tmp'); temp.write_text(json.dumps(obj,indent=2,allow_nan=False)); temp.replace(p)

def job(condition,arm,seed,gpu):
    if STOP.is_set():raise RuntimeError('Queue stopped on prior failure')
    name=f'{condition}_{arm}_s{seed}'; out=ROOT/'jobs'/name; out.mkdir(parents=True,exist_ok=True)
    assert not (out/'result.json').exists(),'Refuse to repeat completed job'
    cmd=[sys.executable,'-u',str(ROOT/'experiment.py'),'run','--gpu',str(gpu),'--condition',condition,'--arm',arm,'--seed',str(seed)]
    with (out/'console.log').open('x') as log:
        p=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)))
        write(out/'process.json',{'pid':p.pid,'command':cmd,'gpu':gpu,'started':time.time()})
        print(json.dumps({'started':name,'pid':p.pid,'gpu':gpu}),flush=True); rc=p.wait()
    if rc:
        STOP.set(); raise RuntimeError(f'{name} failed with code {rc}')
    r=json.loads((out/'result.json').read_text()); print(json.dumps({'completed':name,'seconds':r['elapsed_seconds']}),flush=True); return r

def arm_seed(arm,seed,gpu):return [job(c,arm,seed,gpu) for c in ['N','H','Z']]

def summarize(all_results):
    import numpy as np
    from scipy import stats
    index={(r['condition'],r['arm'],r['seed']):r for r in all_results}; rows=[]; tests=[]
    for c in ['N','H','Z']:
        u=[]; b=[]
        for s in range(5):
            g=index[c,'GM',s]; p=index[c,'PUM',s]
            assert g['common_initialization_sha256']==p['common_initialization_sha256']
            assert g['real']['n_pairs']==p['real']['n_pairs']
            rv=p['real']['pair_acc']; gv=g['real']['pair_acc']; sh=[x['pair_acc'] for x in p['shuffle']]; assert len(sh)==20
            sv=float(np.mean(sh)); u.append(100*(rv-gv)); b.append(100*(rv-sv))
            rows.append({'condition':c,'seed':s,'PUM_real':rv,'GM':gv,'shuffle_mean':sv,'real_minus_GM_pp':u[-1],
                'real_minus_shuffle_pp':b[-1],'capture_auroc':p['capture_auroc'],'n_pairs':p['real']['n_pairs']})
        for name,values in [('real_minus_GM',u),('real_minus_shuffle',b)]:
            x=np.array(values); sd=float(x.std(ddof=1)); mean=float(x.mean()); half=float(stats.t.ppf(.975,4)*sd/np.sqrt(5))
            pv=float(stats.ttest_1samp(x,0).pvalue) if sd else (1. if mean==0 else 0.)
            tests.append({'condition':c,'contrast':name,'values_pp':values,'mean_pp':mean,'sd_pp':sd,'ci95_pp':[mean-half,mean+half],'p_two_sided':pv})
    order=np.argsort([x['p_two_sided'] for x in tests]); q=1.
    for rank in range(6,0,-1):
        j=int(order[rank-1]); q=min(q,tests[j]['p_two_sided']*6/rank); tests[j]['q_bh_6_tests']=q
    write(ROOT/'final_summary.json',{'state':'completed','fits':30,'shuffle_evaluations':300,'generation_seed':0,'training_seeds':list(range(5)),
        'tests':tests,'per_seed':rows,'interpretation':'Conditional on one frozen generating instance. Non-significance is not equivalence; Z has shared generating weights, not absence of all user structure.'})
    with (ROOT/'final_per_seed.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def main():
    gpus=[int(x) for x in os.environ['CRC_GPUS'].split(',')]
    assert len(gpus)==2 and gpus[0]!=gpus[1], 'Set CRC_GPUS to two distinct GPU IDs'
    lock=(ROOT/'queue.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert json.loads((ROOT/'preflight'/'report.json').read_text())['status']=='passed'
    started=time.time(); results=[]
    for seed in range(5):
        write(ROOT/'queue_status.json',{'state':'running','pid':os.getpid(),'started':started,'seed_in_progress':seed,'completed_fits':len(results),'planned_fits':30,'gpus':gpus})
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(arm_seed,'GM',seed,gpus[0]),pool.submit(arm_seed,'PUM',seed,gpus[1])]
            for future in futures:results.extend(future.result())
    summarize(results)
    write(ROOT/'queue_status.json',{'state':'completed','pid':os.getpid(),'started':started,'finished':time.time(),'completed_fits':30,'shuffle_evaluations':300})

if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(ROOT/'queue_status.json',{'state':'failed','pid':os.getpid(),'error':repr(e),'traceback':traceback.format_exc()}); raise
