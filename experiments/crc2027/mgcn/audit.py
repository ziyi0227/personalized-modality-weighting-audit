"""Fixed-commit MGCN, with hooks only on user fusion coefficients.

The author's forward and loss are inherited without rewriting either function.
The runner replaces test-driven hyperparameter selection with validation-only
selection and saves the actual best-validation checkpoint.
"""
from pathlib import Path
import os, sys, json, time, random, hashlib, argparse, traceback, gc, contextlib

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'dependencies'))
sys.path.insert(0,str(ROOT/'code'))
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'tmp'/'mpl'))
os.environ.setdefault('TMPDIR',str(ROOT/'tmp'))
os.chdir(ROOT/'code')
import numpy as np
import pandas as pd
import torch
from torch import nn
from models.mgcn import MGCN
from utils.configurator import Config
from utils.dataset import RecDataset
from utils.dataloader import TrainDataLoader, EvalDataLoader
from utils.utils import init_seed, early_stopping, get_sparse_laplacian
from common.trainer import Trainer
from utils.metrics import recall_, ndcg_

torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False

def write_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False)); temp.replace(path)

def save_torch(path,obj):
    path=Path(path); temp=path.with_suffix(path.suffix+'.tmp')
    torch.save(obj,temp); temp.replace(path)

def hash_tensor(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def state_digest(model,common_only=False):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        if common_only and k.startswith('shared_'): continue
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class TraceTrainLoader(TrainDataLoader):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs); self.epoch_batch_hashes=[]
    def __iter__(self):
        self.epoch_batch_hashes=[]
        return super().__iter__()
    def _next_batch_data(self):
        b=super()._next_batch_data()
        if len(self.epoch_batch_hashes)<2: self.epoch_batch_hashes.append(hash_tensor(b))
        return b

class AuditMGCN(MGCN):
    def __init__(self,config,dataset,arm):
        super().__init__(config,dataset)
        assert arm in ['real','global']; self.arm=arm
        self.permutation=None; self.capture=False; self.coefficients={}
        if arm=='global':
            self.shared_common=nn.Parameter(torch.zeros(2))
            self.shared_image=nn.Parameter(torch.zeros(self.embedding_dim))
            self.shared_text=nn.Parameter(torch.zeros(self.embedding_dim))
        self.softmax.register_forward_hook(self._hook('common'))
        self.gate_image_prefer.register_forward_hook(self._hook('image'))
        self.gate_text_prefer.register_forward_hook(self._hook('text'))
    def _hook(self,name):
        def hook(module,inputs,output):
            users=output[:self.n_users]
            if self.arm=='global':
                raw=getattr(self,'shared_'+name)
                coef=torch.softmax(raw,dim=0) if name=='common' else torch.sigmoid(raw)
                users=coef.unsqueeze(0).expand(self.n_users,-1)
            elif self.permutation is not None:
                users=users[self.permutation]
            if self.capture: self.coefficients[name]=users.detach().clone()
            if self.arm=='real' and self.permutation is None: return output
            return torch.cat([users,output[self.n_users:]],dim=0)
        return hook

def build(seed,cl,arm,gpu,original=False):
    manifest=json.loads((ROOT/'input_manifest.json').read_text())
    config=Config('MGCN','baby',{'data_path':manifest['data_path'],'seed':seed,'cl_loss':cl,'gpu_id':gpu,
        'checkpoint_dir':str(ROOT/'jobs'),'save_recommended_topk':False,'recommend_topk':str(ROOT/'jobs'),
        'metrics':['Recall','NDCG'],'topk':[5,10,20,50]})
    init_seed(seed)
    dataset=RecDataset(config); train,valid,test=dataset.split()
    # The author's quick_start logs each dataset before loader creation;
    # RecDataset.__str__ also initializes inter_num used by the loader.
    for ds in [dataset,train,valid,test]: str(ds)
    loader=TraceTrainLoader(config,train,batch_size=config['train_batch_size'],shuffle=True)
    loader.pretrain_setup()
    valid_loader=EvalDataLoader(config,valid,additional_dataset=train,batch_size=config['eval_batch_size'])
    model=MGCN(config,loader) if original else AuditMGCN(config,loader,arm)
    model=model.to(config['device'])
    return config,model,loader,valid_loader,test

@torch.no_grad()
def evaluate(model,loader,config,output=None):
    model.eval(); user_e,item_e=model.forward(model.norm_adj)
    top=[]
    for batch in loader:
        scores=user_e[batch[0]]@item_e.T
        scores[batch[1][0],batch[1][1]]=-1e10
        assert torch.isfinite(scores).all()
        top.append(torch.topk(scores,max(config['topk']),dim=-1).indices.cpu())
    top=torch.cat(top).numpy(); pos=loader.get_eval_items(); lengths=loader.get_eval_len_list()
    hits=np.array([[i in p for i in row] for p,row in zip(pos,top)],dtype=bool)
    raw_r=recall_(hits,lengths); raw_n=ndcg_(hits,lengths)
    raw={f'{name}@{k}':float(vals[k-1]) for name,vals in [('recall',raw_r),('ndcg',raw_n)] for k in config['topk']}
    rounded={k:round(v,4) for k,v in raw.items()}
    if output is not None:
        discount=1/np.log2(np.arange(2,22)); ideal=np.cumsum(discount)[np.minimum(lengths,20)-1]
        np.savez_compressed(output,user_id=loader.get_eval_users(),top50=top,hits50=hits,relevant_count=lengths,
            recall20=hits[:,:20].sum(1)/lengths,ndcg20=(hits[:,:20]*discount).sum(1)/ideal)
    return {'raw':raw,'author_rounded':rounded,'users':len(pos)}

def get_rng():
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}

def set_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch']); torch.cuda.set_rng_state_all(state['cuda'])

def snapshot(model,trainer,epoch,best_score,best_epoch,cur_step,train):
    return {'model':model.state_dict(),'optimizer':trainer.optimizer.state_dict(),'scheduler':trainer.lr_scheduler.state_dict(),
        'epoch':epoch,'best_score':best_score,'best_epoch':best_epoch,'cur_step':cur_step,'rng':get_rng(),'train_order':train.dataset.df.copy()}

def code_hashes():
    paths=list((ROOT/'code').rglob('*.py'))+[ROOT/'audit.py',ROOT/'schedule.py',ROOT/'prepare.py']
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def verify_frozen_code():
    expected=json.loads((ROOT/'code_manifest.json').read_text())
    assert expected==code_hashes(),'Code changed after preflight freeze'

def run_job(args):
    verify_frozen_code()
    out=ROOT/'jobs'/args.job; out.mkdir(parents=True,exist_ok=True)
    assert not (out/'result.json').exists(), 'Refuse to overwrite a completed job'
    if (out/'last.pt').exists() and not args.resume: raise RuntimeError('Existing checkpoint; explicit --resume required')
    started=time.time(); write_json(out/'status.json',{'state':'running','pid':os.getpid(),'started':started,'args':vars(args)})
    config,model,train,valid,test=build(args.seed,args.cl,args.arm,args.gpu)
    trainer=Trainer(config,model)
    init_hash=state_digest(model,True)
    write_json(out/'config.json',dict(config.final_config_dict,arm=args.arm,phase=args.phase,seed=args.seed,common_initialization_sha256=init_hash,
        total_parameters=sum(x.numel() for x in model.parameters()),precision='float32 TF32 disabled',test_access_during_fit=False))
    first=0; best=-1.; best_epoch=-1; cur_step=0; best_valid=None
    if args.resume:
        ckpt=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(ckpt['model']); trainer.optimizer.load_state_dict(ckpt['optimizer']); trainer.lr_scheduler.load_state_dict(ckpt['scheduler'])
        first=ckpt['epoch']+1; best=ckpt['best_score']; best_epoch=ckpt['best_epoch']; cur_step=ckpt['cur_step']
        # Original loader shuffles the previous epoch dataframe, so restoring its order is essential.
        train.dataset.df=ckpt['train_order']; set_rng(ckpt['rng'])
        best_valid=json.loads((out/'best_validation.json').read_text())
        if cur_step>config['stopping_step']: first=config['epochs']
    for epoch in range(first,config['epochs']):
        begin=time.time(); model.pre_epoch_processing()
        loss,_=trainer._train_epoch(train,epoch)
        if not np.isfinite(float(loss)): raise RuntimeError(f'Nonfinite training loss at epoch {epoch}')
        trainer.lr_scheduler.step(); model.post_epoch_processing()
        validation=evaluate(model,valid,config)
        score=validation['author_rounded']['recall@20']
        best,cur_step,stop,updated=early_stopping(score,best,cur_step,max_step=config['stopping_step'],bigger=True)
        if updated:
            best_epoch=epoch; best_valid=validation
            save_torch(out/'best.pt',{'model':model.state_dict(),'epoch':epoch,'validation':validation,'arm':args.arm,'seed':args.seed,'cl_loss':args.cl})
            write_json(out/'best_validation.json',validation)
        # Only current last and best are retained, not a copy for every epoch.
        save_torch(out/'last.pt',snapshot(model,trainer,epoch,best,best_epoch,cur_step,train))
        row={'epoch':epoch+1,'loss_sum':float(loss),'valid':validation,'best_epoch':best_epoch+1,'best_recall20':best,
            'cur_step':cur_step,'stop':stop,'seconds':time.time()-begin,'first_two_batch_hashes':train.epoch_batch_hashes,
            'gpu_peak_memory_bytes':torch.cuda.max_memory_allocated()}
        with (out/'epochs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        write_json(out/'status.json',{'state':'training','pid':os.getpid(),'started':started,**row})
        print(json.dumps({'job':args.job,**row}),flush=True)
        if stop: break
    ckpt=torch.load(out/'best.pt',map_location='cpu',weights_only=False); model.load_state_dict(ckpt['model'])
    reloaded=evaluate(model,valid,config,out/'best_validation_users.npz')
    assert reloaded==ckpt['validation'],'Best checkpoint does not reproduce its validation metrics'
    result={'job':args.job,'arm':args.arm,'seed':args.seed,'cl_loss':args.cl,'phase':args.phase,'best_epoch':ckpt['epoch']+1,
        'best_validation':reloaded,'common_initialization_sha256':init_hash,'test_accessed':False}
    if args.phase=='formal':
        test_loader=EvalDataLoader(config,test,additional_dataset=train.dataset,batch_size=config['eval_batch_size'])
        result['test']=evaluate(model,test_loader,config,out/'test_users.npz'); result['test_accessed']=True
        if args.arm=='real':
            activity,perms=permutations(train,model.n_users,args.seed)
            np.savez_compressed(out/'shuffle_maps.npz',activity=activity,permutations=perms)
            model.capture=True; model.permutation=None
            model.forward(model.norm_adj)
            np.savez_compressed(out/'user_coefficients.npz',**{k:v.cpu().numpy() for k,v in model.coefficients.items()})
            model.capture=False; model.coefficients={}; result['shuffle']=[]
            for pi,perm in enumerate(perms):
                model.permutation=torch.as_tensor(perm,device=model.device)
                value=evaluate(model,test_loader,config,out/f'shuffle_{pi:02d}_users.npz')
                result['shuffle'].append(value)
                write_json(out/'status.json',{'state':'evaluating_shuffle','pid':os.getpid(),'completed_permutations':pi+1,'total':20,'started':started})
            model.permutation=None
            assert evaluate(model,test_loader,config)==result['test'],'Shuffle altered model state'
    result.update(elapsed_seconds=time.time()-started,gpu_peak_memory_bytes=torch.cuda.max_memory_allocated())
    write_json(out/'result.json',result)
    write_json(out/'status.json',{'state':'completed','pid':os.getpid(),'elapsed_seconds':time.time()-started,'best_epoch':result['best_epoch']})
    print(json.dumps({'completed':args.job,'elapsed_seconds':result['elapsed_seconds'],'test_accessed':result['test_accessed']}),flush=True)

def permutations(train,n_users,seed):
    counts=train.dataset.df.groupby('userID').size()
    users=np.lexsort((counts.index.to_numpy(),counts.to_numpy()))
    sorted_ids=counts.index.to_numpy()[users]
    activity=np.full(n_users,-1,dtype=np.int64)
    for dec,ids in enumerate(np.array_split(sorted_ids,10)):activity[ids]=dec
    rng=np.random.RandomState(777+seed); all_perms=[]
    for _ in range(20):
        p=np.arange(n_users)
        for dec in np.unique(activity):
            ids=np.where(activity==dec)[0]; p[ids]=ids[rng.permutation(len(ids))]
        all_perms.append(p)
    return activity,np.stack(all_perms)

def check_close(a,b,name,report):
    assert a.shape==b.shape,(name,a.shape,b.shape)
    error=float((a-b).abs().max())
    torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5,msg=name)
    report[name]={'max_abs_error':error,'pass':True}

def preflight(args):
    out=ROOT/'preflight'; out.mkdir(exist_ok=True); report={'status':'running','gpu':args.gpu,'started':time.time()}
    # Duplicate-edge sum and symmetric normalization are checked against a dense reference.
    edge=torch.tensor([[0,0,0,1,2,2],[1,1,2,0,0,2]],device='cuda')
    weights=torch.tensor([1.,2.,4.,3.,4.,2.],device='cuda')
    ei,ew=get_sparse_laplacian(edge,weights,3,'sym')
    dense=torch.zeros(3,3,device='cuda'); dense.index_put_((edge[0],edge[1]),weights,accumulate=True)
    deg=dense.sum(1).pow(-.5); expected=deg[:,None]*dense*deg[None,:]
    got=torch.sparse_coo_tensor(ei,ew,(3,3)).to_dense(); check_close(got,expected,'native_scatter_dense_reference',report)
    config,original,otrain,oval,unused=build(100,.001,'real',args.gpu,True)
    original.eval()
    with torch.no_grad(): base=tuple(x.detach().clone() for x in original.forward(original.norm_adj))
    original_state={k:v.detach().cpu().clone() for k,v in original.state_dict().items()}
    original_hash=state_digest(original)
    base_batches=[next(iter(otrain))]  # separate loader below supplies a contiguous two-batch check
    del base_batches
    config,real,train,valid,unused=build(100,.001,'real',args.gpu)
    assert state_digest(real,True)==original_hash
    real.capture=True; real.eval()
    with torch.no_grad(): real_e=real.forward(real.norm_adj)
    for i,name in enumerate(['users','items']):check_close(real_e[i],base[i],'author_forward_'+name,report)
    coeff={k:v.clone() for k,v in real.coefficients.items()}
    real.permutation=torch.arange(real.n_users,device=real.device)
    with torch.no_grad(): identity=real.forward(real.norm_adj)
    for i,name in enumerate(['users','items']):check_close(identity[i],real_e[i],'identity_'+name,report)
    activity,perms=permutations(train,real.n_users,100); perm=torch.tensor(perms[0],device=real.device)
    assert all(np.array_equal(np.sort(p),np.arange(real.n_users)) for p in perms)
    assert np.all(activity[perms]==activity[None,:])
    real.permutation=perm
    with torch.no_grad(): shuffled=real.forward(real.norm_adj)
    for k,v in real.coefficients.items():check_close(v,coeff[k][perm],'shuffle_package_'+k,report)
    check_close(shuffled[1],real_e[1],'shuffle_items_unchanged',report)
    assert float((shuffled[0]-real_e[0]).abs().max())>0
    real.permutation=None; real.capture=False; real.coefficients={}
    # Recompute recipients' fusion independently, using saved upstream intermediates.
    captures={}
    handles=[real.gate_v.register_forward_hook(lambda m,i,o:captures.update(image_features=i[0].detach())),
             real.gate_image_prefer.register_forward_pre_hook(lambda m,i:captures.update(content=i[0].detach())),
             real.query_common.register_forward_pre_hook(lambda m,i:captures.setdefault('modalities',[]).append(i[0].detach()))]
    with torch.no_grad(): real.forward(real.norm_adj)
    for h in handles:h.remove()
    img,txt=captures['modalities']; content=captures['content']; n=real.n_users
    c=coeff['common'][perm,0,None]*img[:n]+coeff['common'][perm,1,None]*txt[:n]
    manual=content[:n]+(coeff['image'][perm]*(img[:n]-c)+coeff['text'][perm]*(txt[:n]-c)+c)/3
    check_close(manual,shuffled[0],'recipient_formula',report)
    # Global model retains exactly the same common initial parameters.
    config,glob,gtrain,gvalid,unused=build(100,.001,'global',args.gpu)
    assert state_digest(glob,True)==original_hash
    assert sum(p.numel() for p in glob.parameters())-sum(p.numel() for p in real.parameters())==130
    glob.capture=True
    with torch.no_grad(): ge=glob.forward(glob.norm_adj)
    check_close(ge[1],real_e[1],'global_initial_item_path',report)
    for k,v in glob.coefficients.items():check_close(v,v[0:1].expand_as(v),'global_constant_'+k,report)
    # Evaluator is mathematically identical to author's implementation, including masking and rounding.
    real_eval=evaluate(real,valid,config,out/'eval_users.npz')
    author_eval=Trainer(config,real).evaluate(valid)
    assert real_eval['author_rounded']==author_eval,(real_eval,author_eval)
    report['author_evaluator_equal']=True
    saved=np.load(out/'eval_users.npz')
    history=train.history_items_per_u
    assert all(not any(int(i) in history[int(u)] for i in rec) for u,rec in zip(saved['user_id'],saved['top50']))
    report['train_positives_masked']=True
    report['split_sizes']={'train':len(train.dataset.df),'validation':len(valid.dataset.df),'test':len(unused.df)}
    save_torch(out/'reload.pt',{'model':real.state_dict()}); before=state_digest(real)
    real.load_state_dict(torch.load(out/'reload.pt',map_location='cpu',weights_only=False)['model'])
    assert evaluate(real,valid,config)==real_eval and state_digest(real)==before
    report['checkpoint_reload_equal']=True
    # Release extra models before short training. Gradients and one-epoch behavior are checked for both arms.
    del original,original_state,base,real_e,identity,shuffled,manual,captures,coeff,glob,ge
    del real,train,valid,gtrain,gvalid,otrain,oval
    gc.collect(); torch.cuda.empty_cache()
    traces={}
    for arm in ['real','global']:
        config,m,tr,va,unused=build(100,.001,arm,args.gpu)
        trainer=Trainer(config,m)
        before_hash=state_digest(m,True); init_seed(100); tr.pretrain_setup()
        batches=iter(tr); batch=next(batches)
        loss=m.calculate_loss(batch); assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
        if arm=='global':
            assert all(getattr(m,'shared_'+k).grad is not None for k in ['common','image','text'])
            # At the symmetric 0.5 gate initialization the common term cancels
            # algebraically. Its gradient is checked across the epoch below.
            assert all(getattr(m,'shared_'+k).grad.abs().sum()>0 for k in ['image','text'])
        m.zero_grad(set_to_none=True)
        # Reset both loader and all RNG state before the one-epoch smoke.
        init_seed(100); tr.pretrain_setup(); tick=time.time()
        epoch_loss,_=trainer._train_epoch(tr,0); assert np.isfinite(float(epoch_loss))
        if arm=='global':assert all(getattr(m,'shared_'+k).detach().abs().sum()>0 for k in ['common','image','text'])
        metrics=evaluate(m,va,config)
        traces[arm]={'init':before_hash,'batches':tr.epoch_batch_hashes,'seconds':time.time()-tick,'loss_sum':float(epoch_loss),'validation':metrics}
        save_torch(out/f'{arm}_smoke.pt',{'model':m.state_dict()})
        assert evaluate(m,va,config)==metrics
        del m,tr,va,trainer,batch,loss,batches
        gc.collect(); torch.cuda.empty_cache()
    assert traces['real']['init']==traces['global']['init']
    assert traces['real']['batches']==traces['global']['batches']
    report.update(status='passed',short_runs=traces,finished=time.time(),cuda_device=torch.cuda.get_device_name(),code_sha256=code_hashes(),test_data_evaluated=False)
    write_json(out/'report.json',report); write_json(ROOT/'code_manifest.json',code_hashes())
    print(json.dumps(report,indent=2),flush=True)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('action',choices=['preflight','run'])
    parser.add_argument('--gpu',type=int,default=0); parser.add_argument('--arm',choices=['real','global'],default='real')
    parser.add_argument('--phase',choices=['tune','formal'],default='tune'); parser.add_argument('--seed',type=int,default=100)
    parser.add_argument('--cl',type=float,default=.001); parser.add_argument('--job'); parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(); os.environ['CUDA_VISIBLE_DEVICES']=str(args.gpu)
    if args.action=='preflight': preflight(args)
    else:
        assert args.job
        try:run_job(args)
        except BaseException as exc:
            write_json(ROOT/'jobs'/args.job/'status.json',{'state':'failed','pid':os.getpid(),'error':repr(exc),'traceback':traceback.format_exc()})
            raise

if __name__=='__main__':main()
