"""Table 4 (call-site probe), table 5 (masking), figure A (state probe), consistency checks -> sol_gpu/results/phase1_controlled/phase2.md + figures."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.expanduser("~") + "/project/sol_gpu/results/phase1_controlled"
FIG = f"{R}/figures"
CORE = [("transformer", "Transformer"), ("gdn", "GDN"), ("gdn_h3", "GDN hybrid 3:1")]
ATTN = {"gdn_h3": [2, 5, 8, 11, 14, 17, 20, 23]}


def main():
    os.makedirs(FIG, exist_ok=True)
    L = []
    P = L.append

    if os.path.exists(f"{R}/consistency.txt"):
        P("## Consistency checks (call-site logits vs one full forward pass)\n")
        P("```\n" + open(f"{R}/consistency.txt").read().strip() + "\n```\n")

    P("## Table 4: call-site probe, 16 intervening definitions (test split by repo; chance 12.5%)\n")
    P("position 'call' = token before the name (candidates: whole-name embedding); "
      "'first' = the first name token (candidates: embedding of the rest of the name)\n")
    P("| model | position | n test | model acc (prefix) | best layer (by val) | probe acc there | no-def control | shuffled | oldest-def control | last layer | right when model wrong (n) |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for (t, lab), pos in [(c, q) for q in ("call", "first") for c in CORE]:
        p = f"{R}/probe/{t}{'_first' if pos == 'first' else ''}.json"
        if not os.path.exists(p):
            P(f"| {lab} | {pos} | not run |||||||||")
            continue
        s = json.load(open(p))
        b, last = s["best"], s["layers"][-1]
        P(f"| {lab} | {pos} | {s['n_test']} | {100*s['model_acc_test_prefix']:.0f}% | {b['layer']} | {100*b['test_acc']:.0f}% | "
          f"{100*b['nodef_acc']:.0f}% | {100*b['shuffled_acc']:.0f}% | {100*b['oldest_acc']:.0f}% | {100*last['test_acc']:.0f}% | "
          f"{100*b['remembered_but_wrong']:.0f}% ({b['n_model_wrong_test']}) |")
        n = len(s["layers"]) - 1
        xs = [r["layer"] / n for r in s["layers"]]
        if pos != "first":
            continue
        line, = ax.plot(xs, [100 * r["test_acc"] for r in s["layers"]], marker=".", label=lab)
        ax.plot(xs, [100 * r["nodef_acc"] for r in s["layers"]], ls=":", color=line.get_color())
    ax.axhline(12.5, color="gray", lw=0.6)
    ax.set_xlabel("relative depth (0 = embeddings, 1 = last layer)")
    ax.set_ylabel("8-way probe accuracy at the call site (%)")
    ax.set_title("probe at the first name token: is the rest of the name there? 16 intervening defs\n"
                 "(solid = with def, dotted = def removed)", fontsize=8)
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{FIG}/table4_callsite_probe.png", dpi=150); plt.close(fig)
    P("\n'right when model wrong' = probe picks the right name on test examples the model got wrong (prefix metric).\n")

    P("## Readout at the first name token through the model's own output layer (logit lens, no training)\n")
    P("8 candidates scored by the logit of the first token of the rest of each name; accuracy with the def "
      "and with the def removed (the gap is what the definition adds).\n")
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for t, lab in CORE:
        p = f"{R}/probe/{t}_lens.json"
        if not os.path.exists(p):
            P(f"- {lab}: not run")
            continue
        s = json.load(open(p))
        a, b = s["def16"]["acc_per_layer"], s["nodef16"]["acc_per_layer"]
        n = len(a) - 1
        gapl = [100 * (x - y) for x, y in zip(a, b)]
        first_sig = next((i for i, g in enumerate(gapl) if g >= 5), None)
        P(f"- {lab} (n={s['def16']['n']}): last layer {100*a[-1]:.0f}% with def vs {100*b[-1]:.0f}% without; "
          f"the def first adds >= 5 points at layer {first_sig} of {n}")
        ax.plot([i / n for i in range(n + 1)], gapl, marker=".", label=lab)
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("relative depth (0 = embeddings, 1 = output)")
    ax.set_ylabel("accuracy with def − without (points)")
    ax.set_title("logit lens at the first name token, 16 intervening defs", fontsize=9)
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{FIG}/lens_first_token.png", dpi=150); plt.close(fig)
    P("")

    P("## Table 5: which layers carry the name (accuracy, prefix metric; 4 defs → 32 defs)\n")
    conds = ["none", "attn_nodef", "clear", "both", "rand_mask"]
    names = {"none": "no masking", "attn_nodef": "attention can't see the def", "clear": "linear state reset after the def",
             "both": "both", "rand_mask": "attention can't see a random span (control)"}
    P("| model | n | " + " | ".join(names[c] for c in conds) + " |")
    P("|---|---|" + "---|" * len(conds))
    for t, lab in [("gdn_h3", "GDN hybrid 3:1"), ("transformer", "Transformer (reference)"), ("gdn", "GDN (reference)")]:
        p = f"{R}/mask/{t}_summary.json"
        if not os.path.exists(p):
            P(f"| {lab} | not run |" + "|" * len(conds))
            continue
        s = json.load(open(p))
        a = s["acc"]
        P(f"| {lab} | {s['n']} | " + " | ".join(f"{100*a[f'{c}_4']['prefix']:.0f} → {100*a[f'{c}_32']['prefix']:.0f}" for c in conds) + " |")
    P("\nFor the Transformer, 'linear state reset' does nothing (no linear layers); for GDN, 'attention can't see' does nothing.\n")

    P("## Figure A: can the call-site query still read the name from each linear layer's state?\n")
    for t, lab in [("gdn", "GDN, query of the token before the name"), ("gdn_first", "GDN, query of the first name token"),
                   ("gdn_h3_first", "GDN hybrid 3:1, query of the first name token")]:
        p = f"{R}/state_probe/{t}.json"
        if not os.path.exists(p):
            P(f"- {lab}: not run")
            continue
        s = json.load(open(p))
        grid = s["test_acc"]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        im = ax.imshow([[100 * v for v in row] for row in grid], aspect="auto", cmap="viridis", vmin=0, vmax=100, origin="lower")
        ax.set_yticks(range(len(s["linear_layers"])))
        ax.set_yticklabels([str(l) for l in s["linear_layers"]], fontsize=6)
        ax.set_xticks(range(len(s["checkpoints"])))
        ax.set_xticklabels([c.replace("after def ", "") for c in s["checkpoints"]], fontsize=7)
        ax.set_xlabel("checkpoint: after intervening def k  (last = call site)")
        ax.set_ylabel("linear layer index")
        ax.set_title(f"{lab}: 8-way probe on S·q_call (chance 12.5%), n={s['n']}", fontsize=9)
        fig.colorbar(im, ax=ax, label="test accuracy (%)")
        fig.tight_layout(); fig.savefig(f"{FIG}/figA_state_{t}.png", dpi=150); plt.close(fig)
        first, lastc = [row[0] for row in grid], [row[-1] for row in grid]
        best = max(range(len(grid)), key=lambda i: lastc[i])
        P(f"- {lab} (n={s['n']}): best layer at the call site = {s['linear_layers'][best]} with {100*lastc[best]:.0f}%; "
          f"mean over layers {100*sum(first)/len(first):.0f}% after def 7 → {100*sum(lastc)/len(lastc):.0f}% at the call. "
          f"Figure: sol_gpu/results/phase1_controlled/figures/figA_state_{t}.png")
    P("\n## Forget-gate decay over the inserted span (32 blocks' worth of tokens; no training)\n")
    P("log10 of how much the gates alone shrink what was stored right after the target def, slowest channel per layer "
      "(median over examples). 0 = kept, -1 = 10x smaller, -5 = gone.\n")
    for t, lab in [("gla", "GLA"), ("gdn", "GDN"), ("gdn_h3", "GDN hybrid 3:1 (linear layers)")]:
        p = f"{R}/gate_decay/{t}.json"
        if not os.path.exists(p):
            P(f"- {lab}: not run")
            continue
        s = json.load(open(p))
        P(f"**{lab}** (n={s['n']}, span tokens: " + ", ".join(f"{c} {v:.0f}" for c, v in s["span_tokens"].items()) + ")\n")
        P("| layer | " + " | ".join(str(x["layer"]) for x in s["per_layer"]["def32"]) + " |")
        P("|---|" + "---|" * len(s["per_layer"]["def32"]))
        for c, name in [("def32", "definitions"), ("cmt32", "comments"), ("rep32", "repeated line")]:
            P(f"| {name} | " + " | ".join(f"{x['log10_slowest']:.1f}" for x in s["per_layer"][c]) + " |")
        P("")
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for c, name in [("def32", "definitions"), ("cmt32", "comments"), ("rep32", "repeated line")]:
            ax.plot([x["layer"] for x in s["per_layer"][c]], [x["log10_slowest"] for x in s["per_layer"][c]], marker="o", label=name)
        ax.set_xlabel("layer"); ax.set_ylabel("log10 retention, slowest channel")
        ax.set_title(f"{lab}: forget-gate decay over the inserted span", fontsize=9)
        ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{FIG}/gate_decay_{t}.png", dpi=150); plt.close(fig)
    open(f"{R}/phase2.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
