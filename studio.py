import json,time,threading,webbrowser,sys,os,subprocess,platform,traceback,uuid,shutil,base64,io,csv
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,os.getcwd())
import numpy as np, psutil,torch
from torch import nn
torch.set_num_threads(2)
runs=Path('runs')
runs.mkdir(exist_ok=True)
stop=threading.Event()
lock=threading.Lock()
live={'status':'Ready','history':[]}
def hardware():
    m=psutil.virtual_memory()
    import winreg
    cpu=winreg.QueryValueEx(winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0'),'ProcessorNameString')[0]
    try: gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free,memory.total,utilization.gpu','--format=csv,noheader'],timeout=3,creationflags=0x08000000).decode().strip()
    except Exception: gpu='Unavailable'
    return dict(cpu=cpu,gpu_free_total_load=gpu,RAM_GB=[round(x/2**30,2) for x in (m.available,m.total)],disk_free_GB=round(shutil.disk_usage('.').free/2**30,1),CUDA=torch.cuda.is_available(),torch=str(torch.__version__),python=platform.python_version())
def save(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,allow_nan=False,indent=2),encoding='utf8')
    tmp.replace(p)
def check():
    if stop.is_set() or time.monotonic()>deadline: raise InterruptedError('Stopped or time limit reached')
def run(c):
    global live,deadline
    live=dict(status='Running',history=[])
    try:
        deadline=time.monotonic()+min(3600,max(1,float(c.get('seconds',300))))
        hw=hardware()
        for config in trials(c):
            check()
            d=runs/uuid.uuid4().hex[:12]
            d.mkdir()
            live=dict(id=d.name,status='Running',timestamp=time.strftime('%Y-%m-%d %H:%M:%S'),hardware=hw,history=[],config=config)
            save(d/'config.json',config)
            start=time.monotonic()
            experiment(config,d,live)
            live.update(seconds=round(time.monotonic()-start,4),status='Complete')
            save(d/'result.json',live)
    except Exception as e:
        traceback.print_exc()
        live['status']=str(e) or type(e).__name__
        if 'out of memory' in str(e).lower(): live['status']+=' • Reduce batch size or select CPU.'
    finally: lock.release()
def trials(c): return [c]
def integer(c,k,l,h):
    v=int(c[k])
    if not l<=v<=h: raise ValueError(f'{k} must be between {l} and {h}')
    return v
def folder(k):
    if len(k)!=12 or any(x not in '0123456789abcdef' for x in k): raise ValueError('Invalid run ID')
    return runs/k
def read(p): return json.loads(p.read_text(encoding='utf8'))
def action(k,c): raise ValueError('Unknown operation')
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def reply(self,data,t='application/json'):
        self.send_response(200)
        self.send_header('Content-Type',t+'; charset=utf-8')
        self.send_header('Content-Security-Policy',"default-src 'self' 'unsafe-inline' data:; frame-ancestors 'none'")
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.headers.get('Host')!=host or self.path!='/': return self.send_error(404)
        self.reply(Path('index.html').read_bytes(),'text/html')
    def do_POST(self):
        if self.headers.get('Host')!=host or self.headers.get('Origin')!='http://'+host or self.headers.get('X-Studio')!='1': return self.send_error(403)
        try:
            n=int(self.headers['Content-Length'])
            if not 0<n<=32000000: raise ValueError('Request too large')
            c=json.loads(self.rfile.read(n))
            k=self.path[1:]
            if k=='start':
                if not lock.acquire(False): raise ValueError('Already running')
                stop.clear()
                threading.Thread(target=run,args=(c,),daemon=True).start()
                v=True
            elif k=='stop': stop.set(); v=True
            elif k=='quit':
                stop.set()
                threading.Thread(target=self.server.shutdown).start()
                v=True
            elif k=='hardware': v=hardware()
            elif k=='state': v=dict(live,busy=lock.locked())
            elif k=='list': v=[p.parent.name for p in sorted(runs.glob('*/result.json'),key=lambda p:p.stat().st_mtime,reverse=True)]
            elif k=='load': v=read(folder(c)/'result.json')
            else: v=action(k,c)
            data=json.dumps(v,allow_nan=False).encode()
        except Exception as e: data=json.dumps(dict(error=str(e))).encode()
        self.reply(data)
def main():
    global host
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as s:
        host='127.0.0.1:'+str(s.server_port)
        Path('session.txt').write_text(host)
        if '--headless' not in sys.argv: webbrowser.open('http://'+host)
        s.serve_forever()
        stop.set()
        lock.acquire(timeout=10)
from sklearn import datasets,metrics
from sklearn.model_selection import train_test_split
from safetensors.torch import save_file,load_file
import onnxruntime as ort,itertools,random
from PIL import Image
def dataset(c):
    name=c['dataset']
    if name=='Digits':
        a=datasets.load_digits(); x=a.images[:,None]/16; y=a.target
    elif name in ('Iris','Diabetes'):
        x,y=(datasets.load_iris if name=='Iris' else datasets.load_diabetes)(return_X_y=True)
    elif name=='CSV':
        a=np.loadtxt(io.StringIO(c['data']),delimiter=',',skiprows=1,ndmin=2)
        x,y=a[:,:-1],a[:,-1]
    elif name=='Images':
        x=[]; y=[]
        for label,b in c['images']:
            x.append(np.asarray(Image.open(io.BytesIO(base64.b64decode(b))).convert('L').resize((28,28)))/255)
            y.append(label)
        x=np.array(x)[:,None]
    else:
        import torchvision.datasets as tv
        a=getattr(tv,{'MNIST':'MNIST','Fashion-MNIST':'FashionMNIST'}[name])('data',train=True,download=True)
        x=a.data.numpy()[:,None]/255.; y=a.targets.numpy()
    task=c['task']
    cls=task=='Classification'
    if not np.isfinite(x).all() or len(x)<20 or x.size>50000000: raise ValueError('Check dataset size and finite numeric features')
    labels=[]
    if cls:
        labels,y=np.unique(y,return_inverse=True)
        labels=labels.tolist()
        if not 2<=len(labels)<=100: raise ValueError('Expected 2–100 classes')
    seed=integer(c,'seed',0,999999)
    tr,other=train_test_split(np.arange(len(x)),test_size=.3,random_state=seed,stratify=y if cls else None)
    va,te=train_test_split(other,test_size=.5,random_state=seed,stratify=y[other] if cls else None)
    x=torch.tensor(x,dtype=torch.float32)
    mean,std=0.,1.
    if x.ndim==2 and c.get('normalize'):
        mean=x[tr].mean(0); std=x[tr].std(0).clamp_min(1e-6)
        x=(x-mean)/std
    y=torch.tensor(y,dtype=torch.long if cls else torch.float)
    if task=='Reconstruction': y=x.flatten(1)
    elif not cls: y=y[:,None]
    bce=c['loss']=='BCEWithLogitsLoss'
    if cls!=(c['loss'] in ['CrossEntropyLoss','BCEWithLogitsLoss']) or (bce and len(labels)!=2): raise ValueError('Loss incompatible with task or class count')
    if bce: y=y.float()[:,None]
    info=dict(shape=list(x.shape[1:]),classes=labels,counts=np.unique(y.numpy(),return_counts=True)[1].tolist() if cls else [],split=list(map(len,[tr,va,te])),mean=np.asarray(mean).tolist(),std=np.asarray(std).tolist(),preview=x[tr[:2]].tolist())
    return x,y,tr,va,te,info, (len(labels) if cls and not bce else y.shape[1])
def build(layers,shape,out):
    if len(layers)>30: raise ValueError('Maximum 30 layers')
    a=[]; rows=[]; z=torch.zeros(2,*shape); total=0; units=0
    for k,v in layers+[['Output',out]]:
        w=z.shape[1]
        n=int(v)
        if k in ['Linear','Conv2D','Output'] and not 1<=n<=4096: raise ValueError('Invalid width')
        if k in ['Linear','Output'] and z.ndim!=2: raise ValueError('Add Flatten before '+k)
        if k in ['Conv2D','MaxPooling','AveragePooling'] and z.ndim!=4: raise ValueError(k+' needs image tensors')
        if k=='Conv2D' and (n>128 or n*z.shape[-1]**2>150000): raise ValueError('Reduce channels')
        if w*n>5000000: raise ValueError('Reduce layer size')
        layer={'Linear':lambda:nn.Linear(w,n),'Output':lambda:nn.Linear(w,n),'Conv2D':lambda:nn.Conv2d(w,n,3,padding=1),'BatchNormalization':lambda:(nn.BatchNorm2d if z.ndim==4 else nn.BatchNorm1d)(w),'MaxPooling':lambda:nn.MaxPool2d(2),'AveragePooling':lambda:nn.AvgPool2d(2),'Dropout':lambda:nn.Dropout(float(v)),**{s:getattr(nn,s) for s in ['Flatten','ReLU','LeakyReLU','GELU','Sigmoid','Tanh']}}[k]()
        with torch.no_grad(): z=layer.eval()(z)
        units+=z[0].numel()
        p=sum(t.numel() for t in layer.parameters()); total+=p
        if total>6000000 or units>300000: raise ValueError('Model exceeds studio limits')
        rows.append([k,list(z.shape[1:]),p]); a.append(layer)
    return nn.Sequential(*a),dict(layers=rows,parameters=total,bytes=total*4,units=units)
def action(k,c):
    if k=='predict':
        d=folder(c['id']); r=read(d/'result.json')
        if r['config']['task']!='Classification' or len(r['data']['shape'])!=3: raise ValueError('Select an image classifier')
        im=Image.open(io.BytesIO(base64.b64decode(c['image']))).convert('L').resize(tuple(r['data']['shape'][1:]))
        o=ort.InferenceSession(str(d/'model.onnx')).run(None,{'x':np.asarray(im,dtype=np.float32)[None,None]/255})[0]
        return r['data']['classes'][int(o.argmax() if o.size>1 else o.item()>0)]
    *_,info,out=dataset(c)
    return dict(data=info,**build(c['layers'],info['shape'],out)[1])
def trials(c):
    if not c.get('search'): return [c]
    keys=['lr','batch','width','dropout','optimizer']
    grid=json.loads(c['grid'])
    if not grid or set(grid)-set(keys) or any(not 1<=len(v)<=6 for v in grid.values()): raise ValueError('Invalid grid')
    combos=list(itertools.product(*grid.values()))
    if c['search']=='Random': random.Random(int(c['seed'])).shuffle(combos)
    configs=[]
    for values in combos[:integer(c,'limit',1,12)]:
        a={**c,**dict(zip(grid,values))}
        a['layers']=[[k,a.get({'Linear':'width','Dropout':'dropout'}.get(k,''),v)] for k,v in c['layers']]
        configs.append(a)
    return configs
def experiment(c,d,r):
    seed=int(c['seed']); torch.manual_seed(seed)
    x,y,tr,va,te,info,out=dataset(c)
    model,summary=build(c['layers'],info['shape'],out)
    batch=integer(c,'batch',2,512)
    if summary['units']*batch>12000000: raise ValueError('Reduce batch size')
    dev=c['device']
    if dev not in ['cpu','cuda'] or dev=='cuda' and not torch.cuda.is_available(): raise ValueError('CUDA requires CUDA PyTorch')
    model.to(dev)
    if dev=='cuda': torch.cuda.reset_peak_memory_stats()
    r.update(data=info,summary=summary,diagnostics={})
    save(d/'architecture.json',c['layers'])
    np.savez(d/'split.npz',train=tr,validation=va,test=te)
    opt={s:getattr(torch.optim,s) for s in ['Adam','AdamW','SGD','RMSprop']}[c['optimizer']](model.parameters(),lr=float(c['lr']),weight_decay=float(c['decay']))
    sched=torch.optim.lr_scheduler.StepLR(opt,max(1,int(c['step'])),gamma=.5 if int(c['step']) else 1)
    loss={s:getattr(nn,s) for s in ['CrossEntropyLoss','BCEWithLogitsLoss','L1Loss','MSELoss']}[c['loss']]()
    cls=c['task']=='Classification'
    def pred(o): return o.argmax(1) if out>1 else (o>0).float()
    def stats(t):
        t=t.detach().float().flatten()[:2048].cpu()
        return [float(t.mean()),float(t.std(unbiased=False)),float(t.min()),float(t.max())]
    def hook(i):
        def collect(m,inp,o):
            if m.training and first:
                row=dict(activation=stats(o))
                if isinstance(m,nn.ReLU): row['zero_fraction']=float((o==0).float().mean())
                if hasattr(m,'weight'): row['weights']=stats(m.weight)
                r['diagnostics'][str(i)]=row
                if o.requires_grad: o.register_hook(lambda g:row.update(activation_gradient_norm=float(g.norm())))
        return collect
    handles=[m.register_forward_hook(hook(i)) for i,m in enumerate(model)]
    amp=dev=='cuda' and c.get('amp',False)
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    start=0; best=float('inf'); stale=0
    if c.get('resume'):
        prev=folder(c['resume'])
        old=read(prev/'config.json')
        if any(old.get(k)!=c.get(k) for k in ['layers','dataset','data','images','task','seed','optimizer','loss','normalize']): raise ValueError('Checkpoint configuration mismatch')
        ck=torch.load(prev/'last.pt',weights_only=True,map_location='cpu')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); start=ck['epoch']
    initial=[p.detach().clone() for p in model.parameters()]
    @torch.no_grad()
    def evaluate(ids):
        model.eval()
        o=torch.cat([model(x[t].to(dev)).cpu() for t in np.array_split(ids,max(1,int(np.ceil(len(ids)/batch))))])
        return o,float(loss(o,y[ids]))
    if not 0<float(c['lr'])<=1 or float(c['clip'])<0: raise ValueError('Invalid learning rate or clip threshold')
    for epoch in range(start,integer(c,'epochs',1,500)):
        check(); model.train(); t=time.perf_counter(); total=correct=0
        ids=np.random.default_rng(seed+epoch).permutation(tr)
        for j in range(0,len(ids),batch):
            check(); first=j==0
            ix=ids[j:j+batch]
            if len(ix)==1 and j: ix=ids[j-1:j+1]
            a,b=x[ix].to(dev),y[ix].to(dev)
            if c.get('augment') and a.ndim==4 and cls: a=torch.roll(a,int(torch.randint(-1,2,())),3)
            opt.zero_grad()
            with torch.autocast(device_type=dev,enabled=amp): o=model(a); l=loss(o,b)
            scaler.scale(l).backward(); scaler.unscale_(opt)
            norm=float(nn.utils.clip_grad_norm_(model.parameters(),float(c['clip']) or float('inf'),error_if_nonfinite=True))
            scaler.step(opt); scaler.update()
            total+=l.item()*len(ix)
            if cls: correct+=int((pred(o)==b).sum())
            r['batch']=min(1,(j+batch)/len(ids))
        o,val=evaluate(va); elapsed=time.perf_counter()-t
        row=dict(epoch=epoch+1,loss=total/(len(ids)+int(len(ids)%batch==1)),validation=val,lr=opt.param_groups[0]['lr'],duration=elapsed,samples_s=len(tr)/elapsed,gradient=norm,RAM_MB=psutil.Process().memory_info().rss/2**20,VRAM_MB=torch.cuda.max_memory_allocated()/2**20 if dev=='cuda' else 0)
        if cls: row.update(accuracy=correct/(len(ids)+int(len(ids)%batch==1)),val_accuracy=float((pred(o)==y[va]).float().mean()))
        row['signals']=[]
        if norm<1e-7: row['signals'].append('Very small gradient')
        if norm>100: row['signals'].append('Large gradient')
        if val>row['loss']*1.5: row['signals'].append('Validation gap')
        if any(x.get('zero_fraction',0)>.95 for x in r['diagnostics'].values()): row['signals'].append('High ReLU inactivity')
        r['history'].append(row); sched.step()
        if val<best:
            best=val; stale=0; save_file(model.state_dict(),str(d/'best.safetensors')); r['best']=row
        else: stale+=1
        torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),epoch=epoch+1),d/'temp.pt')
        (d/'temp.pt').replace(d/'last.pt')
        if stale>=int(c['patience'])>0: break
    for h in handles: h.remove()
    if not r['history']: raise ValueError('Increase total epochs to resume')
    model.load_state_dict(load_file(str(d/'best.safetensors')))
    r['updated']=any(not torch.equal(a,b) for a,b in zip(initial,model.parameters()))
    if not c.get('search'):
        o,test=evaluate(te); b=y[te]; r['test_loss']=test
        if cls:
            p=pred(o); cm=metrics.confusion_matrix(b,p)
            r.update(accuracy=metrics.accuracy_score(b,p),matrix=cm.tolist(),report=metrics.classification_report(b,p,output_dict=True,zero_division=0))
        elif c['task']=='Regression': r.update(MAE=float(metrics.mean_absolute_error(b,o)),RMSE=float(((b-o)**2).mean().sqrt()),R2=float(metrics.r2_score(b,o)))
        else: r.update(original=b[0].tolist(),reconstructed=o[0].tolist(),errors=((o-b)**2).mean(1).tolist())
    model.cpu().eval(); a=x[va[:2]]
    torch.onnx.export(model,a,str(d/'model.onnx'),input_names=['x'],output_names=['y'],dynamic_axes={'x':{0:'batch'},'y':{0:'batch'}},opset_version=17,dynamo=False)
    session=ort.InferenceSession(str(d/'model.onnx'),providers=['CPUExecutionProvider'])
    f=lambda:session.run(None,{'x':a.numpy()})[0]
    np.testing.assert_allclose(f(),model(a).detach().numpy(),rtol=1e-4,atol=1e-5)
    times=[]
    for _ in range(50):
        t=time.perf_counter(); f(); times.append((time.perf_counter()-t)*1000)
    r['onnx_ms_batch2']=float(np.median(times))
if __name__=='__main__': main()
