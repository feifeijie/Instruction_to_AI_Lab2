"""Run all conditions, retaining timing trials, optimization traces and images."""
from pathlib import Path
import csv, json, platform, sys, time, statistics, argparse
import numpy as np
import torch, torchvision, PIL
from PIL import Image
from models import Features, optimize, load_generator

ROOT = Path(__file__).resolve().parents[1]
STYLES = ('monet', 'ukiyoe')
PHOTOS = ('city', 'alt')
COND = {'weak': (1, 0), 'nst': (5, 0), 'strong': (25, 0), 'edge': (5, 2)}
device = 'cuda' if torch.cuda.is_available() else 'cpu'


def sync():
    if device == 'cuda':
        torch.cuda.synchronize()


def load(name):
    im = Image.open(ROOT/'inputs'/f'{name}.jpg').convert('RGB')
    if name == 'ukiyoe':
        im = im.crop((16, 12, 583, 390))  # omit the unprinted paper margin
    size = (640, 480) if name in PHOTOS else (512, round(512*im.height/im.width))
    im = im.resize(size, Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(im)).to(device).float().permute(2,0,1)[None].contiguous()/255


def save(x, path):
    data = x[0].permute(1,2,0).clamp(0,1).mul(255).round().byte().cpu().numpy()
    Image.fromarray(data).save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=ROOT/'repeat')
    p.add_argument('--weights', type=Path, default=ROOT.parent/'weights')
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    (out/'steps').mkdir(exist_ok=True)
    torch.manual_seed(417)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    env = dict(python=sys.version, torch=torch.__version__, torchvision=torchvision.__version__,
               numpy=np.__version__, pillow=PIL.__version__, platform=platform.platform(),
               device=torch.cuda.get_device_name() if device=='cuda' else 'cpu',
               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), settings=COND)
    print(env)
    (out/'environment.json').write_text(json.dumps(env, indent=2), encoding='utf8')
    inputs = {n:load(n) for n in PHOTOS+STYLES}
    for n, x in inputs.items():
        save(x, out/f'{n}.png')
    with (out/'timings.csv').open('w',newline='') as tf, (out/'trace.csv').open('w',newline='') as hf:
        timers, traces = csv.writer(tf), csv.writer(hf)
        timers.writerow(['name','trial','seconds'])
        traces.writerow(['name','step','content','style','tv','gradient','total'])
        for s in STYLES:
            gen = load_generator(args.weights/f'style_{s}.pth').to(device)
            for n in PHOTOS:
                tag = f'{n}_{s}_gan'
                x = inputs[n]
                times = []
                with torch.inference_mode():
                    for i in range(12):
                        sync()
                        start = time.perf_counter()
                        y = (gen(2*x-1)+1)/2
                        sync()
                        dt = time.perf_counter()-start
                        if i >= 2:
                            times.append(dt)
                            timers.writerow([tag,i-1,dt])
                save(y,out/f'{tag}.png')
                print(tag,statistics.median(times),flush=True)
                tf.flush()
            del gen
        net = Features(args.weights/'vgg19-dcbb9e9d.pth').to(device)
        optimize(net,inputs['city'],inputs['monet'],5,0,steps=3)
        for n in PHOTOS:
            for key,(weight,guard) in COND.items():
                for s in STYLES:
                    tag = f'{n}_{s}_{key}'
                    sync()
                    start = time.perf_counter()
                    frames, hist = optimize(net, inputs[n], inputs[s], weight, guard)
                    sync()
                    elapsed = time.perf_counter()-start
                    timers.writerow([tag,1,elapsed])
                    assert torch.isfinite(hist).all()
                    for (i,x), stats in zip(frames.items(),hist.tolist()):
                        traces.writerow([tag,i]+stats)
                        if i in (10,30,90) and key=='nst':
                            save(x, out/'steps'/f'{tag}_{i}.png')
                    save(frames[180],out/f'{tag}.png')
                    print(tag, round(elapsed,3), hist[-1].tolist(),flush=True)
                    tf.flush()
                    hf.flush()


if __name__ == '__main__':
    main()
