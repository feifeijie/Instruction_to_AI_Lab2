"""Reproduce the experiment without changing the archived results."""
import argparse, hashlib, subprocess, sys, urllib.request
from pathlib import Path

root = Path(__file__).resolve().parent
base = 'https://efrosgans.eecs.berkeley.edu/cyclegan/pretrained_models/'
pt = 'https://download.pytorch.org/models/'
assets = {
 'style_monet.pth': (base, 'efdad8782a185c2c423559449a2f3e33a6eeadc7d042ada98ffa848e6b055142'),
 'style_ukiyoe.pth': (base,'2377efc6cf9afebd0053e5b540547d5cf3da651c745a86533c7f34e5076b5fa7'),
 'vgg19-dcbb9e9d.pth': (pt,'dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44'),
 'resnet18-f37072fd.pth': (pt,'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec')}
# Use an existing cache if the file is nested in the local revision folder.
cache = root.parent / 'weights'
if not cache.is_dir() and all((root.parent.parent/'weights'/n).is_file() for n in assets):
    cache = root.parent.parent/'weights'
p = argparse.ArgumentParser()
p.add_argument('--weights',type=Path,default=cache)
p.add_argument('--out',type=Path,default=root/'repeat')
p.add_argument('--metrics-only', action='store_true',help='Re-evaluate previously generated files under --out')
p.add_argument('--extension-only',action='store_true',help='Run additional experiments on a completed baseline directory')
args=p.parse_args()
if args.metrics_only and args.extension_only:
    p.error('Choose one mode')
if args.out.resolve().is_relative_to((root/'results').resolve()):
    raise SystemExit('Please keep the original results and choose a different output folder.')
args.weights.mkdir(exist_ok=True, parents=True)
for name,(url,sha) in assets.items():
    if args.metrics_only and not name.startswith('resnet'):
        continue
    path = args.weights/name
    tmp = path.with_suffix('.part')
    if not path.exists():
        print('Downloading',name,flush=True)
        urllib.request.urlretrieve(url+name, tmp)
        src = tmp
    else:
        src = path
    with src.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=sha:
            raise ValueError(str(src)+' SHA256 mismatch')
    if src==tmp:
        tmp.replace(path)
extras = ['scale','reference','norm_control','transfer','diagnostics',
          'anatomy','gradient_check','blend','comparison','regions','contours','boundary','roof']
if args.metrics_only:
    # norm_control.csv compares floating point tensors before quantization and
    # therefore cannot be reconstructed just by reading PNG files.
    steps = ['metrics','figures','scale','reference','transfer','diagnostics','blend']
    if (args.out/'anatomy'/'groups.csv').is_file():
        steps.append('comparison')
    if (args.out/'regions'/'alt_swapped.png').is_file():
        steps.append('regions')
    if (args.out/'regions'/'alt_contour.png').is_file():
        steps.append('contours')
    if (args.out/'regions'/'alt_line0.png').is_file():
        steps.extend(['boundary','roof'])
elif args.extension_only:
    steps = extras
else:
    steps = ['run','flip','probe','restore','metrics','figures'] + extras
for step in steps:
    cmd=[sys.executable,'-u','-B',str(root/'src'/(step+'.py')),'--out',str(args.out)]
    if step not in ('scale','figures','diagnostics','comparison','blend','roof'):
        cmd += ['--weights',str(args.weights)]
    if step in ('transfer','regions','contours','boundary') and args.metrics_only:
        cmd += ['--measure']
    print('Running',step,flush=True)
    subprocess.run(cmd,check=True)
print('Complete:',args.out)
