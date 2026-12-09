import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/content/link")
DRIVE = Path("/content/drive/MyDrive/colab/link-w256")
DATA = Path("/content/data")
CONFIG_SRC = REPO / "docs/experiments/configs/cifar10_rat_latent_w256_4l_10k.yaml"
CONFIG = Path("/content/link-w256.yaml")
RUNS = Path("/content/link-runs")
LOG = Path("/content/link-w256-train.log")
REPORT = Path("/content/link-w256-fid.json")

DRIVE.mkdir(parents=True, exist_ok=True)
LOG.parent.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)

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

cfg = yaml.safe_load(CONFIG_SRC.read_text())
cfg["device"] = "cuda:0"
cfg["data"]["root"] = str(DATA)
cfg["data"]["download"] = True
cfg["trainer"]["checkpoint_dir"] = str(RUNS)
cfg["trainer"]["torch_threads"] = 4
cfg["mlflow"]["experiment"] = ""
CONFIG.write_text(yaml.safe_dump(cfg, sort_keys=False))

manifest = {
    "status": "running",
    "tag": "link-w256-10k",
    "commit": subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip(),
    "config": str(CONFIG_SRC),
    "torch": torch.__version__,
    "gpu": torch.cuda.get_device_name(0),
}
(DRIVE / "manifest.json").write_text(json.dumps(manifest, indent=2))

t0 = time.time()
with LOG.open("w") as log:
    train = subprocess.run(
        [sys.executable, "-m", "wink.train", "-c", str(CONFIG)],
        cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
    )
manifest["train_seconds"] = round(time.time() - t0, 1)
manifest["train_rc"] = train.returncode
shutil.copy2(LOG, DRIVE / "train.log")
if train.returncode != 0:
    manifest["status"] = "failed"
    (DRIVE / "manifest.json").write_text(json.dumps(manifest, indent=2))
    raise SystemExit(train.returncode)

ckpt = RUNS / "final.pt"
if not ckpt.exists():
    manifest["status"] = "failed"
    manifest["error"] = "no final.pt"
    (DRIVE / "manifest.json").write_text(json.dumps(manifest, indent=2))
    raise SystemExit(1)
shutil.copy2(ckpt, DRIVE / "final.pt")
for p in RUNS.glob("samples_step_*.png"):
    shutil.copy2(p, DRIVE / p.name)

t1 = time.time()
fid = subprocess.run(
    [sys.executable, "-m", "wink.eval", "-c", str(CONFIG),
     "--checkpoint", str(ckpt), "-n", "10000", "--batch", "64",
     "--workdir", "/content/link-fid", "--out-json", str(REPORT), "--fid"],
    cwd=REPO, capture_output=True, text=True,
)
manifest["fid_seconds"] = round(time.time() - t1, 1)
manifest["fid_rc"] = fid.returncode
manifest["fid_stdout_tail"] = fid.stdout[-2000:]
manifest["fid_stderr_tail"] = fid.stderr[-2000:]
if REPORT.exists():
    report = json.loads(REPORT.read_text())
    shutil.copy2(REPORT, DRIVE / "fid.json")
    manifest["fid"] = report.get("fid")
    manifest["samples"] = report.get("samples")
    manifest["steps"] = report.get("steps")
else:
    (DRIVE / "fid_stderr.log").write_text(fid.stderr)
manifest["status"] = "complete" if fid.returncode == 0 else "fid_failed"
manifest["wall_seconds"] = round(time.time() - t0, 1)
(DRIVE / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2), flush=True)
