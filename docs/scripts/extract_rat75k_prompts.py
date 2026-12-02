"""Extract frozen 75k-RAT last-token latents for zero..nine.

Run from the hijack repo checkout:
    .venv/bin/python /path/to/wink/docs/scripts/extract_rat75k_prompts.py
"""
from pathlib import Path
import sys, torch

HIJACK = Path("/home/pvl/Projects/Deeps/hijack")
sys.path.insert(0, str(HIJACK / "src"))
from hijack.niah import load_wereat_checkpoint  # noqa: E402

CKPT = HIJACK / "exports" / "tessa-step75000-init.pt"
OUT = Path("/home/pvl/Projects/Deeps/wink/docs/experiments/assets/smollm2_75k_mnist_prompts.pt")
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

cfg, teacher, model = load_wereat_checkpoint(
    CKPT, device="cpu", dtype="float32", release_teacher=False
)
tok = teacher.tokenizer
rows = [torch.zeros(model.config.n_embd, dtype=torch.complex64)]
tokens = []
for word in WORDS:
    ids = tok(word, return_tensors="pt").input_ids
    with torch.no_grad():
        _, h, _ = model(ids, return_latent=True)
    rows.append(h[0, -1, :, 0].detach().cpu())
    tokens.append((word, ids[0].tolist()))

features = torch.stack(rows, dim=0)  # [11, 768]
OUT.parent.mkdir(parents=True, exist_ok=True)
torch.save({"features": features, "tokens": tokens, "step": 75000}, OUT)
print(OUT, tuple(features.shape), features.dtype)
print(tokens)
