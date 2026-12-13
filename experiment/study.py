import argparse,csv,hashlib,importlib.util,json,os,sys,time,traceback
from pathlib import Path
from types import SimpleNamespace
import torch
ROOT=Path('/workspace/grokfast-project')
ap=argparse.ArgumentParser()
ap.add_argument('--mode',choices=['author_baseline','wd_control','ema','norm'],required=True)
ap.add_argument('--seed',type=int,required=True)
ap.add_argument('--budget',type=int,default=50000)
ap.add_argument('--tag',default='formal')
a=ap.parse_args()
label=f'{a.tag}_{a.mode}_seed{a.seed}'
out=ROOT/'runs'/label
out.mkdir(parents=True,exist_ok=False)
meta={'mode':a.mode,'seed':a.seed,'budget':a.budget,'label':label,'status':'running','started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'torch':torch.__version__,'cuda':torch.cuda.is_available()}
def save(): (out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
def digest(t): return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
sys.path.insert(0,str(ROOT/'author'))
spec=importlib.util.spec_from_file_location('author_main',ROOT/'author/main.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
meta['author_main_sha256']=hashlib.sha256((ROOT/'author/main.py').read_bytes()).hexdigest()
meta['study_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
cfg=SimpleNamespace(label=label,seed=a.seed,p=97,budget=a.budget,batch_size=512,lr=.001,beta1=.9,beta2=.98,weight_decay=0 if a.mode=='author_baseline' else .005,optimizer='Adam',filter='none' if a.mode in ['author_baseline','wd_control'] else 'ema',alpha=.98,window_size=100,lamb=2.,two_stage=False,save_weights=False)
meta['configuration']=vars(cfg);save()
original_decoder=m.Decoder
def decoder(*args,**kwargs):
    model=original_decoder(*args,**kwargs)
    meta['initialization_sha256']=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    meta['parameters']=sum(p.numel() for p in model.parameters())
    save()
    return model
m.Decoder=decoder
original_randperm=torch.randperm
def audited_randperm(*args,**kwargs):
    idx=original_randperm(*args,**kwargs)
    if args and args[0]==97*96 and 'train_indices_sha256' not in meta:
        split=idx.numel()//2
        meta['train_indices_sha256']=digest(idx[:split]);meta['validation_indices_sha256']=digest(idx[split:])
        save()
        torch.randperm=original_randperm
    return idx
torch.randperm=audited_randperm
original_filter=m.gradfilter_ema
filter_calls=0
norm_audits=[]
def norm_filter(model,grads=None,alpha=.98,lamb=2.):
    global filter_calls
    raw={n:p.grad.detach().clone() for n,p in model.named_parameters() if p.requires_grad and p.grad is not None}
    grads=original_filter(model,grads=grads,alpha=alpha,lamb=lamb)
    filter_calls+=1
    audit=filter_calls<=3 or filter_calls%1000==0
    errors=[];undefined=0
    for n,p in model.named_parameters():
        if n not in raw: continue
        target=p.grad.detach().norm()
        denom=raw[n].norm()
        p.grad.data=raw[n]*(target/denom.clamp_min(torch.finfo(raw[n].dtype).tiny))
        if audit:
            if denom.item()==0 and target.item()!=0: undefined+=1
            errors.append(float(((p.grad.detach().norm()-target).abs()/target.clamp_min(1e-30)).item()))
    if audit: norm_audits.append({'step':filter_calls,'max_relative_norm_error':max(errors,default=0),'undefined_zero_direction_parameters':undefined})
    return grads
if a.mode=='norm':m.gradfilter_ema=norm_filter
os.chdir(ROOT/'author')
started=time.perf_counter()
try:
    if not torch.cuda.is_available():raise RuntimeError('GPU unavailable; do not silently run formal experiment on CPU')
    m.main(cfg)
    result_path=ROOT/'author/results'/('res_'+label+'.pt')
    d=torch.load(result_path,map_location='cpu')
    n=len(d['val_acc'])
    with (out/'metrics.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['mode','seed','step','train_accuracy','validation_accuracy','train_loss','validation_loss','data_type'])
        w.writerows([a.mode,a.seed,int(d['its'][i]),d['train_acc'][i],d['val_acc'][i],d['train_loss'][i],d['val_loss'][i],'MEASURED_AUTHOR_CODE'] for i in range(n))
    def crossing(threshold,window):
        for i in range(n-window+1):
            if all(v>=threshold for v in d['val_acc'][i:i+window]):
                return {'onset_step':int(d['its'][i]),'confirmation_step':int(d['its'][i+window-1])}
        return None
    meta['thresholds']={str(t):{'first':crossing(t,1),'sustained_100_evaluations':crossing(t,100)} for t in [.9,.95,.99]}
    meta['recorded_evaluations']=n
    meta['last_recorded_step']=int(d['its'][-1])
    meta['final_validation_accuracy']=d['val_acc'][-1]
    meta['result_sha256']=hashlib.sha256(result_path.read_bytes()).hexdigest()
    meta['norm_audits']=norm_audits
    if int(d['its'][-1])!=a.budget:raise RuntimeError('Result checkpoint does not cover the requested budget')
    meta['status']='completed';meta['returncode']=0
except BaseException as exc:
    meta['status']='failed';meta['error']=repr(exc);meta['returncode']=1
    traceback.print_exc()
finally:
    torch.randperm=original_randperm
    meta['wall_seconds']=time.perf_counter()-started
    meta['finished_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    save();print(json.dumps(meta),flush=True)
if meta['status']!='completed':raise SystemExit(1)
