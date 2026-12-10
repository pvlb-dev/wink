import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/content/link")
DRIVE = Path("/content/drive/MyDrive/colab/link-diag")
DATA = Path("/content/data")
CONFIG = Path("/content/link-diag.yaml")
LOG = Path("/content/link-diag-train.log")
REPORT = Path("/content/link-diag-report.json")

DRIVE.mkdir(parents=True, exist_ok=True)
if REPO.exists():
    shutil.rmtree(REPO)
REPO.mkdir(parents=True)
subprocess.run(["tar", "-xzf", "/content/link-src.tar.gz", "-C", str(REPO)], check=True)
(DATA / "cifar10").mkdir(parents=True, exist_ok=True)

print("extracted", flush=True)
import torch  # noqa: E402

print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0), flush=True)
if torch.cuda.device_count() < 1:
    raise SystemExit("no GPU")


def run_heartbeat(cmd, log_path, label):
    """Run a long command while printing a heartbeat so the Colab client stays attached."""
    with open(log_path, "wb") as log:
        p = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while p.poll() is None:
            time.sleep(15)
            print(f"{label} heartbeat {int(time.time()-t0)}s", flush=True)
        print(f"{label} rc {p.returncode} {int(time.time()-t0)}s", flush=True)
        return p.returncode


print("installing tardits (no FID; diagnostic only)", flush=True)
rc = run_heartbeat(
    [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "tardits>=0.3.0"],
    "/content/link-diag-pip.log", "pip",
)
if rc:
    print(open("/content/link-diag-pip.log", errors="replace").read()[-3000:], flush=True)
    raise SystemExit(rc)

sys.path.insert(0, str(REPO / "src"))
os.environ["PYTHONPATH"] = str(REPO / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")

import yaml  # noqa: E402

cfg = yaml.safe_load((REPO / "docs/experiments/configs/cifar10_rat_latent_w256_4l_10k.yaml").read_text())
cfg["device"] = "cuda:0"
cfg["data"]["root"] = str(DATA)
cfg["data"]["download"] = True
cfg["trainer"].update(
    max_iters=int(os.environ.get("DIAG_ITERS", "1000")),
    eval_interval=250, eval_iters=4,
    save_interval=0, sample_interval=0,
    checkpoint_dir=str(DRIVE / "runs"), torch_threads=4,
)
cfg["mlflow"]["experiment"] = ""
CONFIG.write_text(yaml.safe_dump(cfg, sort_keys=False))

manifest = {
    "status": "running",
    "tag": "link-diag-" + os.environ.get("DIAG_ITERS", "1000"),
    "config": "cifar10_rat_latent_w256_4l_10k",
    "pos_embed": cfg["model"]["pos_embed"],
    "space": cfg["diffusion"]["space"],
    "unit_rms": cfg["diffusion"]["latent_unit_rms"],
    "gpu": torch.cuda.get_device_name(0),
}
(DRIVE / "manifest.json").write_text(json.dumps(manifest, indent=2))

print("training 1k", flush=True)
rc = run_heartbeat(
    [sys.executable, "-m", "wink.train", "-c", str(CONFIG)],
    str(LOG), "train",
)
if rc:
    manifest["status"] = "train_failed"
    (DRIVE / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(LOG.read_text(errors="replace")[-3000:], flush=True)
    raise SystemExit(rc)
shutil.copy2(LOG, DRIVE / "train.log")

from wink.models import load_checkpoint  # noqa: E402
from wink.modules.data import DataConfig, load_dataset  # noqa: E402
from wink.modules.logging import save_image_grid  # noqa: E402

print("loading checkpoint and reconstructing", flush=True)
model, arch, mcfg = load_checkpoint(str(DRIVE / "runs/final.pt"), device="cuda:0")
model.eval()
ds = load_dataset(DataConfig(name="cifar10", root=str(DATA), download=True), train=False)
x0 = ds.images[:16].to("cuda:0")
y = ds.labels[:16].to("cuda:0")
with torch.no_grad():
    h0 = model.encode_image(x0, y)
    recon = model.decode_latent(h0)
    t0 = torch.zeros(16, dtype=torch.long, device="cuda:0")
    h_cond = model.forward_latent(h0, t0, y)
    recon_cond = model.decode_latent(h_cond)
mse = torch.nn.functional.mse_loss(recon, x0).item()
mse_cond = torch.nn.functional.mse_loss(recon_cond, x0).item()
save_image_grid(recon, str(DRIVE / "recon.png"), nrow=4, title="latent reconstruct")
save_image_grid(recon_cond, str(DRIVE / "recon_cond.png"), nrow=4, title="latent reconstruct + condition")
manifest.update({
    "status": "complete",
    "recon_mse": mse,
    "recon_cond_mse": mse_cond,
    "latent_rms": float(h0.abs().pow(2).mean().sqrt()),
    "latent_mean_abs": float(h0.abs().mean()),
})
(DRIVE / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2), flush=True)
