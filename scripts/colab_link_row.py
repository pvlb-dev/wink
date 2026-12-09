import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/content/link")
RESULTS = Path("/content/link-results-row")
DATA = Path("/content/data")
CONFIG = Path("/content/link-w256.yaml")
LOG = Path("/content/link-w256-row-train.log")
REPORT = Path("/content/link-w256-row-fid.json")

if REPO.exists():
    shutil.rmtree(REPO)
REPO.mkdir(parents=True)
subprocess.run(["tar", "-xzf", "/content/link-src.tar.gz", "-C", str(REPO)], check=True)
RESULTS.mkdir(parents=True, exist_ok=True)
(DATA / "cifar10").mkdir(parents=True, exist_ok=True)

import torch  # noqa: E402

print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0), flush=True)
if torch.cuda.device_count() < 1:
    raise SystemExit("no GPU")

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "tardits>=0.3.0", "pytorch-fid>=0.3.0"],
    check=True,
)
sys.path.insert(0, str(REPO / "src"))
os.environ["PYTHONPATH"] = str(REPO / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")

import yaml  # noqa: E402

cfg = yaml.safe_load(
    (REPO / "docs/experiments/configs/cifar10_rat_latent_w256_4l_rowrope_10k.yaml").read_text()
)
cfg["device"] = "cuda:0"
cfg["data"]["root"] = str(DATA)
cfg["data"]["download"] = True
cfg["trainer"]["checkpoint_dir"] = str(RESULTS / "runs")
cfg["trainer"]["torch_threads"] = 4
cfg["mlflow"]["experiment"] = ""
CONFIG.write_text(yaml.safe_dump(cfg, sort_keys=False))

manifest = {
    "status": "running",
    "tag": "link-w256-row-10k",
    "git": "baa8fc2",
    "config": "cifar10_rat_latent_w256_4l_rowrope_10k",
    "pos_embed": cfg["model"]["pos_embed"],
    "space": cfg["diffusion"]["space"],
    "unit_rms": cfg["diffusion"]["latent_unit_rms"],
    "torch": torch.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "train_seconds": None,
    "fid": None,
}
(RESULTS / "manifest.json").write_text(json.dumps(manifest, indent=2))

t0 = time.time()
with LOG.open("w") as log:
    train = subprocess.run(
        [sys.executable, "-m", "wink.train", "-c", str(CONFIG)],
        cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
    )
manifest["train_seconds"] = round(time.time() - t0, 1)
manifest["train_rc"] = train.returncode
if train.returncode != 0:
    manifest["status"] = "failed"
    (RESULTS / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(LOG.read_text()[-4000:], flush=True)
    raise SystemExit(train.returncode)

ckpt = RESULTS / "runs/final.pt"
if not ckpt.exists():
    manifest["status"] = "failed"
    manifest["error"] = "no final.pt"
    (RESULTS / "manifest.json").write_text(json.dumps(manifest, indent=2))
    raise SystemExit(1)

t1 = time.time()
fid = subprocess.run(
    [sys.executable, "-m", "wink.eval", "-c", str(CONFIG),
     "--checkpoint", str(ckpt), "-n", "10000", "--batch", "64",
     "--workdir", "/content/link-fid", "--out-json", str(REPORT), "--fid"],
    cwd=REPO, capture_output=True, text=True,
)
manifest["fid_seconds"] = round(time.time() - t1, 1)
manifest["fid_rc"] = fid.returncode
manifest["fid_stdout_tail"] = fid.stdout[-3000:]
manifest["fid_stderr_tail"] = fid.stderr[-3000:]
if REPORT.exists():
    report = json.loads(REPORT.read_text())
    shutil.copy2(REPORT, RESULTS / "fid.json")
    manifest["fid"] = report.get("fid")
    manifest["samples"] = report.get("samples")
    manifest["steps"] = report.get("steps")
else:
    (RESULTS / "fid_stderr.log").write_text(fid.stderr)
manifest["status"] = "complete" if fid.returncode == 0 else "fid_failed"
manifest["wall_seconds"] = round(time.time() - t0, 1)
(RESULTS / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2), flush=True)
