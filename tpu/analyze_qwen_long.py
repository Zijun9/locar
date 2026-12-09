import glob, json, os, random
R = os.environ.get("RESULTS", "results_tpu")
def ci(d, n=2000, seed=0):
    rng = random.Random(seed); v = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return f"{sum(d) / len(d):+.1f} [{v[int(0.025 * n)]:+.1f}, {v[int(0.975 * n) - 1]:+.1f}]"
rows = []
for f in sorted(glob.glob(os.path.join(R, "qwen", "qwen35_08b_long.part*.json"))):
    rows += [json.loads(l) for l in open(f)]
out = ["# Qwen3.5-0.8B-Base at long range (CPU, HF reference; 150 CCEval xfile items; unrelated blocks inserted)\n",
       "| setting | n | median length (tokens) | plain prefix | repeat_filt − plain (headroom) | all attention blocked − plain | plain first-token | repeat_filt − plain (first-token) |",
       "|---|---|---|---|---|---|---|---|"]
for L in ("0", "8192", "16384"):
    s = [r[L] for r in rows if L in r and all(r[L].get(a) for a in ("plain", "repeat_filt", "block_all"))]
    if not s:
        continue
    p = lambda a, k: [100.0 * x[a][k] for x in s]
    ln = sorted(x["plain"]["ntok"] for x in s)[len(s) // 2]
    out.append(f"| {'original prompt' if L == '0' else L} | {len(s)} | {ln} | {sum(p('plain', 'prefix')) / len(s):.1f} | "
               f"{ci([a - b for a, b in zip(p('repeat_filt', 'prefix'), p('plain', 'prefix'))])} | "
               f"{ci([a - b for a, b in zip(p('block_all', 'prefix'), p('plain', 'prefix'))])} | {sum(p('plain', 'first')) / len(s):.1f} | "
               f"{ci([a - b for a, b in zip(p('repeat_filt', 'first'), p('plain', 'first'))])} |")
open(os.path.join(R, "qwen_long.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
