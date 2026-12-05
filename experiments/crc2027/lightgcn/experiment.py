from pathlib import Path
import os,sys,argparse,json,hashlib,time,traceback,random,importlib.util,gc
ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(add_help=False); parser.add_argument('--gpu',type=int,default=0)
known,_=parser.parse_known_args(); os.environ['CUDA_VISIBLE_DEVICES']=str(known.gpu)
os.environ.setdefault('OMP_NUM_THREADS','2'); os.environ.setdefault('MKL_NUM_THREADS','2')
sys.path.insert(0,str(ROOT/'code'))
import numpy as np
import torch
import stage5_lgcn as L
torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
DEV='cuda'; DATA=ROOT/'data'
def write(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); t=path.with_suffix(path.suffix+'.tmp')
    t.write_text(json.dumps(obj,indent=2,allow_nan=False)); t.replace(path)
def save(path,obj):
    t=path.with_suffix(path.suffix+'.tmp'); torch.save(obj,t); t.replace(path)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def code_hashes():return {str(p.relative_to(ROOT)):sha(p) for p in list((ROOT/'code').glob('*.py'))+[ROOT/'prepare.py',ROOT/'experiment.py',ROOT/'schedule.py']}
def check_predictions(a,b):
    # Sparse CUDA reductions may vary by a few float32 ulps between calls.
    np.testing.assert_allclose(a,b,atol=1e-6,rtol=1e-5)
    np.testing.assert_array_equal(a>0,b>0)
    return float(np.max(np.abs(a-b)))
def model_hash(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        if k.startswith(('alpha','att_','mwn.')):continue
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def inputs():
    manifest=json.loads((ROOT/'input_manifest.json').read_text()); train=np.load(DATA/'train.npy'); test=np.load(DATA/'test.npy')
    f=np.load(DATA/'features.npz'); feat={k:torch.tensor(f[k],device=DEV) for k in f.files}
    adj=L.build_adj(train,manifest['n_users'],manifest['n_items'])
    return manifest,train,test,feat,adj
def build(arm,seed,manifest,feat,adj):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    return L.LGCNMF(manifest['n_users'],manifest['n_items'],feat,adj,mode=arm.lower()).to(DEV)
def epoch(m,P,opt):
    m.train(); order=torch.randperm(len(P),device=DEV); total=0.; traces=[]
    for start in range(0,len(P),8192):
        ix=order[start:start+8192]; b=P[ix]
        if len(traces)<2:traces.append(hashlib.sha256(ix.cpu().numpy().tobytes()).hexdigest())
        loss=torch.nn.functional.softplus(-(m.score(b[:,0],b[:,1])-m.score(b[:,0],b[:,2]))).mean()
        assert torch.isfinite(loss),'Nonfinite loss'
        opt.zero_grad(); loss.backward(); opt.step(); total+=float(loss.detach())
    m.eval(); return total,traces
@torch.no_grad()
def predict(m,P,path=None):
    p=torch.as_tensor(P,device=DEV); correct=np.empty(len(P),dtype=bool); diff=np.empty(len(P),dtype=np.float32)
    for i in range(0,len(P),16384):
        b=p[i:i+16384]; a=m.score(b[:,0],b[:,1]); c=m.score(b[:,0],b[:,2])
        assert torch.isfinite(a).all() and torch.isfinite(c).all()
        correct[i:i+len(b)]=(a>c).cpu().numpy(); diff[i:i+len(b)]=(a-c).cpu().numpy()
    if path is not None:np.savez_compressed(path,correct=correct,score_difference=diff)
    return {'pair_acc':float(correct.mean()),'n_pairs':len(P),'correct':int(correct.sum()),'ties':int((diff==0).sum())},diff
@torch.no_grad()
def evaluate(m,arm,seed,test,out):
    # Propagation depends on the frozen graph/embeddings, never on user_perm.
    # Cache only during inference; the unchanged model.score/_alpha still run.
    frozen=m._prop(); original=m._prop; m._prop=lambda:frozen
    try:
        real,diff=predict(m,test,out/'test_predictions.npz'); counts=np.load(DATA/'train_pair_counts.npy')
        for label,mask in [('training_users',counts[test[:,0]]>0),('no_training_users',counts[test[:,0]]==0)]:
            real[label]={'pairs':int(mask.sum()),'pair_acc':float((diff[mask]>0).mean()) if mask.any() else None}
        result={'real':real,'shuffle':[]}
        if arm!='BPR':np.save(out/'user_weights.npy',m._alpha(torch.arange(len(counts),device=DEV)).cpu().numpy())
        if arm in ['ATT','MWN']:
            for j,perm in enumerate(np.load(DATA/f'permutations_s{seed}.npy')):
                m.user_perm=torch.tensor(perm,device=DEV)
                metric,_=predict(m,test,out/f'shuffle_{j:02d}_predictions.npz'); result['shuffle'].append(metric)
            m.user_perm=None
            np.testing.assert_array_equal(diff,predict(m,test)[1])
        return result
    finally:m._prop=original; m.user_perm=None

def run(args):
    assert json.loads((ROOT/'code_manifest.json').read_text())==code_hashes(),'Frozen code changed'
    out=ROOT/'jobs'/f'{args.arm}_s{args.seed}'; out.mkdir(parents=True,exist_ok=True)
    assert not (out/'result.json').exists(),'Completed job exists'
    assert args.resume or not (out/'last.pt').exists(),'Explicit resume required'
    started=time.time(); write(out/'status.json',{'state':'loading','pid':os.getpid(),'started':started})
    manifest,train,test,feat,adj=inputs(); m=build(args.arm,args.seed,manifest,feat,adj); init=model_hash(m)
    P=torch.tensor(train,device=DEV); opt=torch.optim.Adam(m.parameters(),lr=.01,weight_decay=1e-6)
    write(out/'config.json',{'arm':args.arm,'seed':args.seed,'epochs':15,'dimension':64,'batch_size':8192,'lr':.01,'weight_decay':1e-6,
        'layers':2,'layer_average':'(E0+E1+E2)/3','normalization':'D^-1/2 A D^-1/2','graph':'pair-winner multigraph',
        'common_initialization_sha256':init,'train_pairs':len(train),'test_pairs':len(test),'test_selects_hyperparameters_or_epoch':False,
        'parameters':sum(p.numel() for p in m.parameters()),'evaluation_propagation_cache':True})
    torch.manual_seed(args.seed); first=0
    if args.resume:
        ck=torch.load(out/'last.pt',map_location='cpu',weights_only=False); m.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer'])
        first=ck['epoch']; torch.set_rng_state(ck['cpu_rng']); torch.cuda.set_rng_state_all(ck['cuda_rng'])
    for ep in range(first,15):
        tick=time.time(); loss,trace=epoch(m,P,opt)
        save(out/'last.pt',{'model':m.state_dict(),'optimizer':opt.state_dict(),'epoch':ep+1,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()})
        row={'state':'training','pid':os.getpid(),'epoch':ep+1,'loss_sum':loss,'seconds':time.time()-tick,
             'first_two_index_hashes':trace,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated()}
        with (out/'epochs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        write(out/'status.json',row); print(json.dumps({'job':out.name,**row}),flush=True)
    save(out/'final.pt',{'model':m.state_dict(),'epoch':15,'arm':args.arm,'seed':args.seed})
    before=predict(m,train[:1024])[1]; m.load_state_dict(torch.load(out/'final.pt',map_location='cpu',weights_only=False)['model'])
    reload_error=check_predictions(before,predict(m,train[:1024])[1])
    write(out/'status.json',{'state':'evaluating','pid':os.getpid(),'started':started})
    result=evaluate(m,args.arm,args.seed,test,out)
    result.update(arm=args.arm,seed=args.seed,elapsed_seconds=time.time()-started,common_initialization_sha256=init,checkpoint_prediction_max_error=reload_error)
    write(out/'result.json',result); write(out/'status.json',{'state':'completed','pid':os.getpid(),'epochs':15,'elapsed_seconds':result['elapsed_seconds']})
    print(json.dumps({'completed':out.name,'seconds':result['elapsed_seconds']}),flush=True)

def preflight(args):
    started=time.time(); out=ROOT/'preflight'; out.mkdir(exist_ok=True); report={'state':'running'}
    manifest,train,test,feat,adj=inputs()
    assert all(sha(DATA/n)==h for n,h in manifest['data_files'].items())
    spec=importlib.util.spec_from_file_location('legacy_lgcn',ROOT/'history'/'stage5_lgcn_original.py')
    old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    tiny=np.array([[0,0,1],[0,0,2],[1,0,1],[1,2,0]],dtype=np.int64); U=3; I=4
    A=np.zeros((U+I,U+I),dtype=np.float32)
    for u,v,_ in tiny:A[u,U+v]+=1; A[U+v,u]+=1
    degree=A.sum(1); inv=np.maximum(degree,1)**-.5; expected=inv[:,None]*A*inv[None,:]
    actual=L.build_adj(tiny,U,I).to_dense().cpu().numpy()
    np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-7)
    np.testing.assert_allclose(old.build_adj(tiny,U,I).to_dense().cpu().numpy()*2,actual,rtol=1e-6,atol=1e-7)
    report['normalization_dense_max_error']=float(np.max(abs(actual-expected)))
    report['legacy_is_half_normalized']=True
    # Full multigraph identity A_norm sqrt(d) = sqrt(d), including isolated nodes.
    deg=np.bincount(np.r_[train[:,0],train[:,1]+manifest['n_users']],minlength=sum([manifest['n_users'],manifest['n_items']])).astype(np.float32)
    rootdeg=torch.tensor(np.sqrt(deg),device=DEV)[:,None]
    torch.testing.assert_close(torch.sparse.mm(adj,rootdeg),rootdeg,atol=2e-4,rtol=2e-5)
    report['full_graph_normalization']=True
    # Compare the wrapper training loop to the preserved original trainer on a tiny graph.
    torch.manual_seed(0); tinyfeat={k:torch.randn(I,3,device=DEV) for k in ['tag','music','meta']}
    tinyadj=L.build_adj(tiny,U,I); batch=np.tile(tiny,(4096,1)); legacy_errors={}
    for arm in ['BPR','GM','ATT','MWN']:
        torch.manual_seed(5); a=L.LGCNMF(U,I,tinyfeat,tinyadj,mode=arm.lower()).to(DEV)
        torch.manual_seed(5); b=L.LGCNMF(U,I,tinyfeat,tinyadj,mode=arm.lower()).to(DEV)
        L.train_lgcn(a,batch,1,5); opt=torch.optim.Adam(b.parameters(),lr=.01,weight_decay=1e-6)
        torch.manual_seed(5); epoch(b,torch.tensor(batch,device=DEV),opt)
        error=max(float((v-b.state_dict()[k]).abs().max()) for k,v in a.state_dict().items())
        assert error<=1e-6,(arm,error); legacy_errors[arm]=error
        del a,b,opt
    report['legacy_training_max_abs_error']=legacy_errors
    hashes={}; traces={}; report['heads']={}; P=torch.tensor(train,device=DEV)
    for arm in ['BPR','GM','ATT','MWN']:
        tick=time.time(); m=build(arm,0,manifest,feat,adj); hashes[arm]=model_hash(m)
        opt=torch.optim.Adam(m.parameters(),lr=.01,weight_decay=1e-6); torch.manual_seed(0)
        loss,trace=epoch(m,P,opt); traces[arm]=trace; small=train[:1024]
        before=predict(m,small)[1]; save(out/f'{arm}.pt',{'model':m.state_dict()})
        m.load_state_dict(torch.load(out/f'{arm}.pt',map_location='cpu',weights_only=False)['model']); reload_error=check_predictions(before,predict(m,small)[1])
        with torch.no_grad():frozen=m._prop()
        original=m._prop; m._prop=lambda:frozen
        cache_error=check_predictions(before,predict(m,small)[1])
        if arm in ['ATT','MWN']:
            m.user_perm=torch.arange(manifest['n_users'],device=DEV)
            check_predictions(before,predict(m,small)[1])
            perm=torch.tensor(np.load(DATA/'permutations_s0.npy')[0],device=DEV)
            with torch.no_grad():allalpha=m._alpha(torch.arange(manifest['n_users'],device=DEV))
            m.user_perm=perm; u=torch.tensor(small[:,0],device=DEV); v=torch.tensor(small[:,1],device=DEV)
            with torch.no_grad():
                torch.testing.assert_close(m._alpha(u),allalpha[perm[u]],atol=1e-6,rtol=1e-5)
                pu,qi=frozen; base=m.bv(v).squeeze(1)+(pu[u]*qi[v]).sum(1); term=torch.zeros(len(u),device=DEV)
                for k,name in enumerate(m.mods):
                    item=torch.nn.functional.normalize(m.proj[name](m._feat[name][v]),dim=1)
                    user=torch.nn.functional.normalize(m.gproj[name](pu[u]),dim=1)
                    term+=allalpha[perm[u],k]*(user*item).sum(1)
                torch.testing.assert_close(m.score(u,v),base+m.scale*term,atol=1e-6,rtol=1e-5)
            m.user_perm=None; check_predictions(before,predict(m,small)[1])
        m._prop=original
        report['heads'][arm]={'one_full_training_epoch':True,'loss_sum':loss,'seconds':time.time()-tick,
            'checkpoint_reload_within_tolerance':True,'reload_max_abs_error':reload_error,'cached_and_uncached_within_tolerance':True,
            'cache_max_abs_error':cache_error,'prediction_signs_equal':True,'shuffle_identity_and_recipient_scoring':arm in ['ATT','MWN']}
        print(json.dumps({'preflight_head':arm,**report['heads'][arm]}),flush=True)
        del m,opt,frozen,original; gc.collect(); torch.cuda.empty_cache()
    assert len(set(hashes.values()))==1 and all(v==traces['BPR'] for v in traces.values())
    report.update(state='passed',common_initialization_equal=True,batch_order_equal=True,train_pairs=len(train),test_pairs=len(test),
        test_metrics_used=False,elapsed_seconds=time.time()-started,code_sha256=code_hashes())
    write(out/'report.json',report); write(ROOT/'code_manifest.json',code_hashes()); print(json.dumps(report,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['run','preflight']); p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--arm',choices=['BPR','GM','ATT','MWN'],default='BPR'); p.add_argument('--seed',type=int,default=0); p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    try:preflight(args) if args.action=='preflight' else run(args)
    except BaseException as e:
        d=ROOT/'preflight' if args.action=='preflight' else ROOT/'jobs'/f'{args.arm}_s{args.seed}'
        write(d/'status.json',{'state':'failed','pid':os.getpid(),'error':repr(e),'traceback':traceback.format_exc()}); raise
if __name__=='__main__':main()
