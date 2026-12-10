import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/content/link")
RESULTS = Path("/content/link-diag")
DATA = Path("/content/data")
CONFIG = Path("/content/link-diag.yaml")
LOG = Path("/content/link-diag-train.log")

if REPO.exists():
    shutil.rmtree(REPO)
REPO.mkdir(parents=True)
subprocess.run(["tar", "-xzf", "/content/link-src.tar.gz", "-C", str(REPO)], check=True)
RESULTS.mkdir(parents=True, exist_ok=True)
(DATA / "cifar10").mkdir(parents=True, exist_ok=True)

import torch  # noqa: E402
print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tardits>=0.3.0", "pytorch-fid>=0.3.0"], check=True)
sys.path.insert(0, str(REPO / "src"))
os.environ["PYTHONPATH"] = str(REPO / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")

import yaml  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision.utils import make_grid  # noqa: E402

cfg = yaml.safe_load((REPO / "docs/experiments/configs/cifar10_rat_latent_w256_4l_10k.yaml").read_text())
cfg["device"] = "cuda:0"
cfg["data"]["root"] = str(DATA)
cfg["data"]["download"] = True
cfg["trainer"].update(max_iters=1000, eval_interval=250, eval_iters=4,
                      save_interval=1000, sample_interval=0,
                      checkpoint_dir=str(RESULTS / "runs"), torch_threads=4)
cfg["mlflow"]["experiment"] = ""
CONFIG.write_text(yaml.safe_dump(cfg, sort_keys=False))

with LOG.open("w") as log:
    r = subprocess.run([sys.executable, "-m", "wink.train", "-c", str(CONFIG)],
                       cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
print("train rc", r.returncode, flush=True)
if r.returncode:
    print(LOG.read_text()[-4000:], flush=True)
    raise SystemExit(r.returncode)

from wink.models import load_checkpoint  # noqa: E402
from wink.modules.data import DataConfig, load_dataset  # noqa: E402
from wink.modules.logging import save_image_grid  # noqa: E402

model, arch, mcfg = load_checkpoint(str(RESULTS / "runs/final.pt"), device="cuda:0")
model.eval()
ds = load_dataset(DataConfig(name="cifar10", root=str(DATA), download=True), train=False)
x0 = ds.images[:16].to("cuda:0")
y = ds.labels[:16].to("cuda:0")
with torch.no_grad():
    h0 = model.encode_image(x0, y)
    recon = model.decode_latent(h0)
    # decode the latent after applying the same position/class path as the denoiser
    h_cond = model.forward_latent(h0, torch.zeros(16, dtype=torch.long, device="cuda:0"), y)
    recon_cond = model.decode_latent(h_cond)
mse = F.mse_loss(recon, x0).item()
mse_cond = F.mse_loss(recon_cond, x0).item()
print("recon mse", mse, "cond", mse_cond, flush=True)
for name, img in (("recon", recon), ("recon_cond", recon_cond)):
    save_image_grid(img, str(RESULTS / f"{name}.png"), nrow=4, title=f"latent {name}")
    print(RESULTS / f"{name}.png", flush=True)
(RESULTS / "diag.json").write_text(json.dumps({
    "train_rc": r.returncode, "train_log": LOG.read_text()[-2000:],
    "recon_mse": mse, "recon_cond_mse": mse_cond,
    "latent_mean_abs": float(h0.abs().mean()),
    "latent_rms": float(h0.abs().pow(2).mean().sqrt()),
}, indent=2))
print("done", flush=True)
