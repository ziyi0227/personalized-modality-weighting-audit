"""Finite queue: 6 validation tuning fits, then 10 formal fits and 100 shuffles."""
from pathlib import Path
import sys, os, json, subprocess, time, traceback, concurrent.futures, threading, fcntl, csv
ROOT=Path(__file__).resolve().parent
STOP=threading.Event()

def write(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(data,indent=2,default=str,allow_nan=False)); tmp.replace(path)

def one(arm,seed,cl,phase,gpu):
    if STOP.is_set():raise RuntimeError('Queue stopped after another job failed')
    job=f'E1_{phase}_{arm}_cl{cl:g}_s{seed}'; out=ROOT/'jobs'/job
    out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():raise RuntimeError(f'Existing result, refusing to repeat {job}')
    command=[sys.executable,'-u',str(ROOT/'audit.py'),'run','--gpu',str(gpu),'--arm',arm,'--phase',phase,'--seed',str(seed),'--cl',str(cl),'--job',job]
    with (out/'console.log').open('x') as log:
        p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)))
        write(out/'process.json',{'pid':p.pid,'command':command,'started':time.time(),'gpu':gpu})
        print(json.dumps({'started':job,'pid':p.pid,'gpu':gpu}),flush=True)
        code=p.wait()
    if code:
        STOP.set(); raise RuntimeError(f'{job} exited {code}; see {out}/console.log')
    result=json.loads((out/'result.json').read_text())
    print(json.dumps({'completed':job,'seconds':result['elapsed_seconds']}),flush=True)
    return result

def tune(arm,gpu):return [one(arm,100,c,'tune',gpu) for c in [.001,.01,.1]]
def formal(arm,gpu,cl):return [one(arm,s,cl,'formal',gpu) for s in range(5)]

def summarize(results):
    import numpy as np
    from scipy import stats
    real={x['seed']:x for x in results['real']}; glob={x['seed']:x for x in results['global']}
    rows=[]; tests=[]
    for metric in ['recall@20','ndcg@20']:
        utility=[]; binding=[]
        for seed in range(5):
            r,g=real[seed],glob[seed]
            assert r['common_initialization_sha256']==g['common_initialization_sha256']
            rv=r['test']['raw'][metric]; gv=g['test']['raw'][metric]
            sh=[x['raw'][metric] for x in r['shuffle']]; sv=float(np.mean(sh))
            utility.append((rv-gv)*100); binding.append((rv-sv)*100)
            rows.append({'metric':metric,'seed':seed,'real':rv,'global':gv,'shuffle_mean':sv,'shuffle_sd':float(np.std(sh,ddof=1)),
                'real_minus_global_pp':(rv-gv)*100,'real_minus_shuffle_pp':(rv-sv)*100})
        for name,values in [('real_minus_global',utility),('real_minus_shuffle',binding)]:
            a=np.array(values); mean=float(a.mean()); sd=float(a.std(ddof=1)); half=float(stats.t.ppf(.975,4)*sd/np.sqrt(5))
            p=float(stats.ttest_1samp(a,0).pvalue) if sd>0 else (1. if mean==0 else 0.)
            tests.append({'metric':metric,'contrast':name,'values_pp':values,'mean_pp':mean,'sd_pp':sd,'ci95_pp':[mean-half,mean+half],'p_two_sided':p})
    order=np.argsort([x['p_two_sided'] for x in tests]); q=1.
    for rank in range(4,0,-1):
        i=int(order[rank-1]); q=min(q,tests[i]['p_two_sided']*4/rank); tests[i]['q_bh_4_tests']=q
    write(ROOT/'final_summary.json',{'status':'completed','fits':16,'formal_seeds':5,'shuffle_evaluations':100,'tests':tests,'per_seed':rows,
        'interpretation':'Full MGCN user fuser audit; report all outcomes; shared arm is not exactly capacity matched.'})
    with (ROOT/'final_per_seed.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def main():
    gpus=[int(x) for x in os.environ['CRC_GPUS'].split(',')]
    assert len(gpus)==2 and gpus[0]!=gpus[1], 'Set CRC_GPUS to two distinct GPU IDs'
    lock=(ROOT/'queue.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert json.loads((ROOT/'preflight'/'report.json').read_text())['status']=='passed'
    started=time.time(); write(ROOT/'queue_status.json',{'state':'tuning','pid':os.getpid(),'started':started,'gpus':gpus,'planned_fits':16})
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures={a:pool.submit(tune,a,g) for a,g in [('real',gpus[0]),('global',gpus[1])]}
        tuned={a:f.result() for a,f in futures.items()}
    selected={a:max(v,key=lambda x:x['best_validation']['author_rounded']['recall@20']) for a,v in tuned.items()}
    assert all(not x['test_accessed'] for values in tuned.values() for x in values)
    write(ROOT/'validation_selection.json',{'selection':'max validation Recall@20, author precision; ties earliest candidate','test_used':False,
        'selected':{a:{'cl_loss':x['cl_loss'],'validation':x['best_validation'],'job':x['job']} for a,x in selected.items()},'all_tuning_results':tuned})
    write(ROOT/'queue_status.json',{'state':'formal','pid':os.getpid(),'started':started,'gpus':gpus,'completed_tuning_fits':6,'formal_fits':10})
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures={a:pool.submit(formal,a,g,selected[a]['cl_loss']) for a,g in [('real',gpus[0]),('global',gpus[1])]}
        results={a:f.result() for a,f in futures.items()}
    summarize(results)
    write(ROOT/'queue_status.json',{'state':'completed','pid':os.getpid(),'started':started,'finished':time.time(),'fits':16,'shuffle_evaluations':100})
    print('COMPLETED all 16 planned fits and 100 shuffle evaluations',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(ROOT/'queue_status.json',{'state':'failed','pid':os.getpid(),'error':repr(e),'traceback':traceback.format_exc(),'timestamp':time.time()})
        raise
