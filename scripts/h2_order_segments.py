import os, subprocess, sys, json, shutil, re
from pathlib import Path
import yaml, torch

ROOT=Path('/home/pvl/Projects/Deeps/wink')
OUT=ROOT/'examples/saved/h2_order'
OUT.mkdir(parents=True,exist_ok=True)
BASE={o:ROOT/f'docs/experiments/configs/mnist_rat_latent_h2_w64_16_classrotor_{o}_5k.yaml' for o in ('before','after')}
STEP=200; TOTAL=5000

def train(order):
    ckpt=None
    for start in range(0,TOTAL,STEP):
        end=start+STEP
        c=yaml.safe_load(BASE[order].read_text())
        c['trainer'].update(initial_step=start,max_iters=end,save_interval=0,sample_interval=0,eval_interval=STEP,eval_iters=10,torch_threads=8)
        c['trainer']['checkpoint_dir']=str(OUT/f'{order}_seg_{end:04d}')
        cfg=ROOT/f'.h2_{order}_{end}.yaml'; cfg.write_text(yaml.safe_dump(c,sort_keys=False))
        cmd=[sys.executable,'-u','-m','wink.train','-c',str(cfg)]
        if ckpt is not None: cmd += ['--init-checkpoint',str(ckpt)]
        log=open(OUT/f'{order}_seg_{end:04d}.log','w')
        p=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=540)
        log.close(); print(order,end,p.returncode,flush=True)
        if p.returncode: raise SystemExit(f'{order} {end} failed')
        ckpt=OUT/f'{order}_seg_{end:04d}'/'final.pt'
        if not ckpt.exists(): raise SystemExit(f'missing {ckpt}')
    shutil.copy2(ckpt, OUT/f'{order}_final.pt')
    # sample final
    sample=OUT/f'{order}_samples.png'
    subprocess.run([sys.executable,'-m','wink.sample','-c',str(cfg),'--checkpoint',str(ckpt),'-n','16','--steps','50','-o',str(sample)],cwd=ROOT,check=True)
    return ckpt

for order in ('before','after'):
    print('START',order,flush=True)
    train(order)
    print('DONE',order,flush=True)
