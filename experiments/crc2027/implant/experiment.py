from pathlib import Path
import os,sys,argparse,json,hashlib,time,traceback,gc,random
ROOT=Path(__file__).resolve().parent
pre=argparse.ArgumentParser(add_help=False); pre.add_argument('--gpu',type=int,default=0)
known,_=pre.parse_known_args(); os.environ['CUDA_VISIBLE_DEVICES']=str(known.gpu)
os.environ.setdefault('OMP_NUM_THREADS','2'); os.environ.setdefault('MKL_NUM_THREADS','2')
sys.path.insert(0,str(ROOT/'code'))
import numpy as np
import torch
import stage5 as S5
from scipy.stats import rankdata
torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
DEV='cuda'; DATA=ROOT/'data'

def write(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False)); tmp.replace(path)

def save(path,obj):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp'); torch.save(obj,tmp); tmp.replace(path)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def code_hashes():return {str(p.relative_to(ROOT)):sha(p) for p in list((ROOT/'code').glob('*.py'))+[ROOT/'prepare.py',ROOT/'experiment.py',ROOT/'schedule.py']}
def model_hash(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        if k.startswith('alpha'):continue
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def build(arm,seed):
    manifest=json.loads((ROOT/'generation_manifest.json').read_text())
    z=np.load(DATA/'features.npz'); feat={m:torch.tensor(z[m],device=DEV) for m in ['tag','music','meta']}
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model=S5.ModalityMF(manifest['n_users'],manifest['n_items'],feat,mode=arm.lower()).to(DEV)
    return model

def pairs(condition):
    return np.concatenate([np.load(DATA/f'{condition}_env{e}.npy') for e in [0,1]]),np.load(DATA/f'{condition}_env2.npy')

def epoch(m,P,opt):
    m.train(); order=torch.randperm(len(P),device=DEV); loss_sum=0.; trace=[]
    for start in range(0,len(P),8192):
        ix=order[start:start+8192]; b=P[ix]; u,vi,vj=b[:,0],b[:,1],b[:,2]
        if len(trace)<2:trace.append(hashlib.sha256(ix.cpu().numpy().tobytes()).hexdigest())
        diff=m.score(u,vi)-m.score(u,vj); loss=torch.nn.functional.softplus(-diff).mean()
        assert torch.isfinite(loss),'Nonfinite loss'
        opt.zero_grad(); loss.backward(); opt.step(); loss_sum+=float(loss.detach())
    m.eval(); return loss_sum,trace

@torch.no_grad()
def predict(m,P,path=None):
    m.eval(); p=torch.as_tensor(P,device=DEV); correct=np.empty(len(P),dtype=bool); diffs=np.empty(len(P),dtype=np.float32)
    for start in range(0,len(P),16384):
        b=p[start:start+16384]; a=m.score(b[:,0],b[:,1]); c=m.score(b[:,0],b[:,2]); assert torch.isfinite(a).all() and torch.isfinite(c).all()
        correct[start:start+len(b)]=(a>c).cpu().numpy(); diffs[start:start+len(b)]=(a-c).cpu().numpy()
    if path is not None:np.savez_compressed(path,correct=correct,score_difference=diffs)
    return {'pair_acc':float(correct.mean()),'n_pairs':len(P),'correct':int(correct.sum()),'ties':int((diffs==0).sum())},diffs

def auc(y,score):
    y=np.asarray(y); n1=int(y.sum()); n0=len(y)-n1
    assert n1 and n0
    return float((rankdata(score,method='average')[y==1].sum()-n1*(n1+1)/2)/(n1*n0))

@torch.no_grad()
def evaluate(m,condition,seed,test,out,shuffles=True):
    real,diffs=predict(m,test,out/'test_predictions.npz')
    counts=np.load(DATA/'train_pair_counts.npy'); seen=counts>0; user_seen=seen[test[:,0]]
    for label,mask in [('training_users',user_seen),('no_training_users',~user_seen)]:
        real[label]={'pairs':int(mask.sum()),'pair_acc':float((diffs[mask]>0).mean()) if mask.any() else None}
    users=torch.arange(len(counts),device=DEV); alpha=m._alpha(users).cpu().numpy(); np.save(out/'user_weights.npy',alpha)
    capture=auc((np.load(DATA/'driver.npy')[seen]==0).astype(int),alpha[seen,0]-alpha[seen,1]) if condition=='H' and m.mode=='pum' else None
    result={'real':real,'capture_auroc':capture,'capture_users':int(seen.sum()) if capture is not None else None,'shuffle':[]}
    if shuffles and m.mode=='pum':
        for j,perm in enumerate(np.load(DATA/f'permutations_s{seed}.npy')):
            m.user_perm=torch.as_tensor(perm,device=DEV)
            value,_=predict(m,test,out/f'shuffle_{j:02d}_predictions.npz'); result['shuffle'].append(value)
        m.user_perm=None
        assert predict(m,test)[0]['pair_acc']==real['pair_acc'],'Shuffle changed restored real predictions'
    return result

def run(args):
    assert json.loads((ROOT/'code_manifest.json').read_text())==code_hashes(),'Code changed after preflight'
    out=ROOT/'jobs'/f'{args.condition}_{args.arm}_s{args.seed}'; out.mkdir(parents=True,exist_ok=True)
    assert not (out/'result.json').exists(),'Completed job exists'
    assert args.resume or not (out/'last.pt').exists(),'Explicit resume required'
    started=time.time(); write(out/'status.json',{'state':'running','pid':os.getpid(),'started':started})
    m=build(args.arm,args.seed); init_hash=model_hash(m); train,test=pairs(args.condition); P=torch.tensor(train,device=DEV)
    opt=torch.optim.Adam(m.parameters(),lr=.01,weight_decay=1e-6)
    torch.manual_seed(args.seed); first=0
    write(out/'config.json',{'condition':args.condition,'arm':args.arm,'seed':args.seed,'generation_seed':0,'epochs':15,'batch_size':8192,'dimension':64,
        'optimizer':'Adam','learning_rate':.01,'weight_decay':1e-6,'common_initialization_sha256':init_hash,'model_code_sha256':sha(ROOT/'code'/'stage5.py'),
        'train_pairs':len(train),'test_pairs':len(test),'test_selects_epoch_or_hyperparameters':False,'parameters':sum(p.numel() for p in m.parameters())})
    if args.resume:
        ck=torch.load(out/'last.pt',map_location='cpu',weights_only=False); m.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); first=ck['epoch']+1
        torch.set_rng_state(ck['cpu_rng']); torch.cuda.set_rng_state_all(ck['cuda_rng'])
    for e in range(first,15):
        tick=time.time(); loss,trace=epoch(m,P,opt)
        save(out/'last.pt',{'model':m.state_dict(),'optimizer':opt.state_dict(),'epoch':e,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()})
        row={'state':'training','pid':os.getpid(),'epoch':e+1,'loss_sum':loss,'seconds':time.time()-tick,'first_two_index_hashes':trace,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated()}
        with (out/'epochs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        write(out/'status.json',row); print(json.dumps({'job':out.name,**row}),flush=True)
    save(out/'final.pt',{'model':m.state_dict(),'epoch':15,'arm':args.arm,'condition':args.condition,'seed':args.seed})
    # A small fixed training subset checks save/reload before test evaluation.
    before=predict(m,train[:1024])[1]
    m.load_state_dict(torch.load(out/'final.pt',map_location='cpu',weights_only=False)['model'])
    np.testing.assert_array_equal(before,predict(m,train[:1024])[1])
    write(out/'status.json',{'state':'evaluating','pid':os.getpid(),'started':started})
    result=evaluate(m,args.condition,args.seed,test,out)
    result.update(condition=args.condition,arm=args.arm,seed=args.seed,generation_seed=0,common_initialization_sha256=init_hash,elapsed_seconds=time.time()-started)
    write(out/'result.json',result); write(out/'status.json',{'state':'completed','pid':os.getpid(),'elapsed_seconds':result['elapsed_seconds'],'epochs':15})
    print(json.dumps({'completed':out.name,'elapsed_seconds':result['elapsed_seconds']}),flush=True)

def preflight(args):
    out=ROOT/'preflight'; out.mkdir(exist_ok=True); manifest=json.loads((ROOT/'generation_manifest.json').read_text()); report={'status':'running','started':time.time()}
    assert all(sha(DATA/n)==h for n,h in manifest['data_files'].items())
    assert auc(np.array([0,1,0,1]),np.ones(4))==.5
    report['auc_tie_handling']=True; report['conditions']={}
    for condition in ['N','H','Z']:
        tr,te=pairs(condition); hashes={}; traces={}; models={}; initial_scores={}
        for arm in ['GM','PUM']:
            m=build(arm,0); hashes[arm]=model_hash(m); initial_scores[arm]=predict(m,tr[:1024])[1]
            opt=torch.optim.Adam(m.parameters(),lr=.01,weight_decay=1e-6); torch.manual_seed(0)
            loss,trace=epoch(m,torch.tensor(tr,device=DEV),opt); assert np.isfinite(loss)
            traces[arm]=trace; models[arm]=m
            p=out/f'{condition}_{arm}.pt'; save(p,{'model':m.state_dict()})
            before=predict(m,tr[:1024]); m.load_state_dict(torch.load(p,map_location='cpu',weights_only=False)['model']); after=predict(m,tr[:1024])
            assert before[0]==after[0]; np.testing.assert_array_equal(before[1],after[1])
            del opt
        assert hashes['GM']==hashes['PUM']; assert traces['GM']==traces['PUM']
        np.testing.assert_array_equal(initial_scores['GM'],initial_scores['PUM'])
        m=models['PUM']; small=tr[:1024]; direct=predict(m,small)
        m.user_perm=torch.arange(manifest['n_users'],device=DEV); identity=predict(m,small)
        np.testing.assert_array_equal(direct[1],identity[1])
        m.user_perm=None; u=torch.tensor(small[:,0],device=DEV); vi=torch.tensor(small[:,1],device=DEV)
        with torch.no_grad(): orig_alpha=m._alpha(u); base=m.bv(vi).squeeze(1)+(m.pu(u)*m.qv(vi)).sum(1)
        perm=torch.tensor(np.load(DATA/'permutations_s0.npy')[0],device=DEV); m.user_perm=perm
        with torch.no_grad():
            shuffled_alpha=m._alpha(u); expected_alpha=torch.softmax(m.alpha(perm[u]),dim=1)
            torch.testing.assert_close(shuffled_alpha,expected_alpha,atol=0,rtol=0)
            mod=torch.zeros(len(u),device=DEV)
            for k,name in enumerate(m.mods):
                item=torch.nn.functional.normalize(m.proj[name](m._feat[name][vi]),dim=1)
                user=torch.nn.functional.normalize(m.gproj[name](m.pu(u)),dim=1)
                mod=mod+shuffled_alpha[:,k]*(user*item).sum(1)
            torch.testing.assert_close(m.score(u,vi),base+m.scale*mod,atol=0,rtol=0)
            assert float((shuffled_alpha-orig_alpha).abs().max())>0
        m.user_perm=None
        report['conditions'][condition]={'initialization_equal':True,'initial_predictions_equal':True,'batch_order_equal':True,'identity_equal':True,
            'recipient_scoring_unchanged':True,'checkpoint_reload_equal':True,'training_pairs':len(tr),'heldout_pairs':len(te),'index_hashes':traces['GM']}
        del m,models,initial_scores
        gc.collect(); torch.cuda.empty_cache()
    # Check training loop against unchanged stage5.train on the same two-batch data.
    tr,_=pairs('N'); small=tr[:16384]
    old=build('GM',4); new=build('GM',4); opt=torch.optim.Adam(new.parameters(),lr=.01,weight_decay=1e-6)
    S5.train(old,small,1,4); torch.manual_seed(4); epoch(new,torch.tensor(small,device=DEV),opt)
    error=0.
    for k,v in old.state_dict().items():
        torch.testing.assert_close(v,new.state_dict()[k],atol=1e-6,rtol=1e-5); error=max(error,float((v-new.state_dict()[k]).abs().max()))
    report.update(status='passed',legacy_training_max_abs_error=error,finished=time.time(),test_metrics_used=False,code_sha256=code_hashes())
    write(out/'report.json',report); write(ROOT/'code_manifest.json',code_hashes()); print(json.dumps(report,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['run','preflight']); p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--condition',choices=['N','H','Z'],default='N'); p.add_argument('--arm',choices=['GM','PUM'],default='GM'); p.add_argument('--seed',type=int,default=0); p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    try:preflight(a) if a.action=='preflight' else run(a)
    except BaseException as e:
        path=ROOT/'preflight' if a.action=='preflight' else ROOT/'jobs'/f'{a.condition}_{a.arm}_s{a.seed}'
        write(path/'status.json',{'state':'failed','pid':os.getpid(),'error':repr(e),'traceback':traceback.format_exc()}); raise

if __name__=='__main__':main()
