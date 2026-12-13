from pathlib import Path
import sys,zipfile
rt=Path(sys.argv[1])
name='LocalNeuralNetworkStudio'
skip={'__pycache__','Scripts','pip','playwright','greenlet','include','cuda','gymnasium','stable_baselines3','matplotlib','pandas','pygame','contourpy','kiwisolver','cycler','fontTools','pyparsing','dateutil','tzdata','pytz'}
skip.discard('cuda')
if 'Reinforcement' in name:
    skip={'__pycache__','Scripts','pip','playwright','greenlet','include','onnx','onnxruntime','sklearn','scipy','torchvision','safetensors'}
if 'Compression' in name: skip.add('torchvision')
with zipfile.ZipFile(name+'.zip','w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for f in [name+'.exe','studio.py','index.html','LICENSE','THIRD_PARTY.md','README.md','SECURITY.md']:
        z.write(f)
    for p in rt.rglob('*'):
        rel=p.relative_to(rt)
        if not p.is_file() or set(rel.parts)&skip or p.suffix in ['.lib','.pdb','.pyc'] or p.name in ['direct_url.json','RECORD']: continue
        if any(part.split('-')[0] in skip and part.endswith('.dist-info') for part in rel.parts): continue
        z.write(p,'rt/'+rel.as_posix())
