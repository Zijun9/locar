"""Figure A (training-free): how much of what each GDN layer's state gives the call-site query right after the target
definition is still there after each intervening definition (cosine of S_t q with S_0 q). From state_lens.py."""
import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.expanduser("~") + "/project/sol_gpu/results/phase1_controlled"
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, (t, lab) in zip(axes, [("gdn", "GDN"), ("gdn_h3", "GDN hybrid 3:1 (linear layers)")]):
    s = json.load(open(f"{R}/state_probe/{t}_lens.json"))
    g = s["retention_cos"]
    im = ax.imshow(g, aspect="auto", origin="lower", vmin=0.3, vmax=1, cmap="viridis")
    ax.set_yticks(range(len(s["linear_layers"]))); ax.set_yticklabels(s["linear_layers"], fontsize=6)
    ax.set_xticks(range(18)); ax.set_xticklabels(["def"] + [str(k) for k in range(1, 17)] + ["call"], fontsize=7)
    ax.set_xlabel("after target def / after def k / at the call", fontsize=8)
    ax.set_ylabel("layer")
    ax.set_title(f"{lab}, n={s['n']}", fontsize=9)
fig.colorbar(im, ax=axes, label="cosine(S_t q, S_0 q): readout still there")
fig.suptitle("Fig A: what the first-name-token query reads from each linear layer state, relative to right after the target def", fontsize=9)
fig.savefig(f"{R}/figures/figA_retention.png", dpi=150, bbox_inches="tight")
print("ok")
