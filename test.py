import sys,os
sys.path.insert(0,os.getcwd())
import studio as s
import json,sys
base=dict(dataset='Digits',task='Classification',loss='CrossEntropyLoss',seed=42,epochs=8,batch=32,lr=.003,optimizer='Adam',decay=0,clip=5,step=0,patience=0,device='cuda' if '--cuda' in sys.argv else 'cpu')
models=[[['Flatten',0],['Linear',64],['ReLU',0]],[['Conv2D',12],['ReLU',0],['MaxPooling',0],['Flatten',0],['Linear',32],['ReLU',0]]]
assert s.build(models[0],[1,8,8],10)[1]['parameters']==4810
try: s.build([['Linear',10]],[1,8,8],10)
except ValueError: pass
else: raise AssertionError
for layers in models:
    s.lock.acquire(); s.run(dict(base,layers=layers))
    r=s.live
    assert r['status']=='Complete',r['status']
    assert r['updated'] and r['diagnostics'] and (s.folder(r['id'])/'last.pt').exists()
    print(r['id'],r['summary']['parameters'],r['best']['loss'],r['accuracy'],r['onnx_ms_batch2'])
    s.save(s.Path(base['device']+layers[0][0]+'.json'),r)
s.stop.set()
try: s.check()
except InterruptedError: pass
else: raise AssertionError
