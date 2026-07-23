"""Training loss curve -> plots/train_loss.png. Reads a checkpoint's trainer_state.json (log_history).
  python eval/plot_train_loss.py [trainer_state.json]   (default: models/counsellor/checkpoint-*/trainer_state.json, latest)
"""
import glob, json, re, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
PLOTS = ROOT / "plots"; PLOTS.mkdir(exist_ok=True)

if len(sys.argv) > 1:
    src = sys.argv[1]
else:
    cks = sorted(glob.glob(str(ROOT / "models" / "counsellor" / "checkpoint-*" / "trainer_state.json")),
                 key=lambda p: int(re.search(r"checkpoint-(\d+)", p).group(1)))
    src = cks[-1] if cks else "/tmp/counsellor_trainlog.json"

h = json.load(open(src))
h = h["log_history"] if isinstance(h, dict) else h
loss = [(x["step"], x["loss"]) for x in h if "loss" in x]
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot([s for s, _ in loss], [l for _, l in loss], lw=1, color="#1f77b4")
ax.set(title="counsellor SFT — training loss", xlabel="step", ylabel="loss"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(PLOTS / "train_loss.png", dpi=120)
print(f"wrote train_loss.png  (from {src}, {len(loss)} points, loss {loss[0][1]:.3f} -> {loss[-1][1]:.3f})")
