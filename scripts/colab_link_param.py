import json, os, shutil, subprocess, sys, time
from pathlib import Path
REPO=Path('/content/link'); NAME=os.environ.get('LINK_TAG','lnf'); CFG_NAME=os.environ.get('LINK_CONFIG','cifar10_rat_latent_w256_4l_lnf_10k'); RESULTS=Path(f'/content/link-{NAME}-results'); DATA=Path('/content/data'); CONFIG=Path(f'/content/link-{NAME}.yaml'); LOG=Path(f'/content/link-{NAME}-train.log'); REPORT=Path(f'/content/link-{NAME}-fid.json')
if REPO.exists(): shutil.rmtree(REPO)
REPO.mkdir(parents=True); subprocess.run(['tar','-xzf','/content/link-src.tar.gz','-C',str(REPO)],check=True)
RESULTS.mkdir(parents=True,exist_ok=True); (DATA/'cifar10').mkdir(parents=True,exist_ok=True)
import torch
print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0), flush=True)
def run(cmd, log_path, label):
    with open(log_path,'wb') as log:
        p=subprocess.Popen(cmd,cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
        t0=time.time()
        while p.poll() is None:
            time.sleep(15); print(f'{label} heartbeat {int(time.time()-t0)}s',flush=True)
        print(f'{label} rc {p.returncode} {int(time.time()-t0)}s',flush=True); return p.returncode
rc=run([sys.executable,'-m','pip','install','-q','--no-cache-dir','tardits>=0.3.0','pytorch-fid>=0.3.0'],f'/content/link-{NAME}-pip.log','pip')
if rc: raise SystemExit(rc)
sys.path.insert(0,str(REPO/'src')); os.environ['PYTHONPATH']=str(REPO/'src')+os.pathsep+os.environ.get('PYTHONPATH','')
import yaml
cfg=yaml.safe_load((REPO/f'docs/experiments/configs/{CFG_NAME}.yaml').read_text())
cfg['device']='cuda:0'; cfg['data']['root']=str(DATA); cfg['data']['download']=True
cfg['trainer'].update(checkpoint_dir=str(RESULTS/'runs'),torch_threads=4)
cfg['mlflow']['experiment']=''; CONFIG.write_text(yaml.safe_dump(cfg,sort_keys=False))
manifest={'status':'running','tag':NAME,'config':CFG_NAME,'pos_embed':cfg['model']['pos_embed'],'final_norm':cfg['diffusion'].get('latent_final_norm'),'rotor_order':cfg['diffusion'].get('latent_rotor_order'),'loss_mix':cfg['diffusion'].get('loss_mix'),'fid':None}
(RESULTS/'manifest.json').write_text(json.dumps(manifest,indent=2))
init=os.environ.get('LINK_INIT','')
train_cmd=[sys.executable,'-m','wink.train','-c',str(CONFIG)]
if init: train_cmd += ['--init-checkpoint', init]
rc=run(train_cmd,str(LOG),'train'); manifest['train_rc']=rc
if rc: manifest['status']='train_failed'; (RESULTS/'manifest.json').write_text(json.dumps(manifest,indent=2)); raise SystemExit(rc)
ck=RESULTS/'runs/final.pt'
rc=run([sys.executable,'-m','wink.eval','-c',str(CONFIG),'--checkpoint',str(ck),'-n','10000','--batch','64','--workdir',f'/content/link-{NAME}-fid','--out-json',str(REPORT),'--fid'],f'/content/link-{NAME}-fid.log','fid'); manifest['fid_rc']=rc
if REPORT.exists():
 rep=json.loads(REPORT.read_text()); manifest['fid']=rep.get('fid'); manifest['samples']=rep.get('samples'); manifest['steps']=rep.get('steps')
manifest['status']='complete' if rc==0 else 'fid_failed'; (RESULTS/'manifest.json').write_text(json.dumps(manifest,indent=2)); print(json.dumps(manifest,indent=2),flush=True)
