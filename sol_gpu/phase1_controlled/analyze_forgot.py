"""Table 4 without a probe: among examples the model gets wrong, did it forget the name or remember it but write wrong?

Uses the model's own log prob of the rest of the correct name (first token given, teacher-forced; 'logprob_rest' in the
eval rows). For a wrong example, 'remembered but wrote wrong' = the correct rest is at least 10x more likely with the
definition than in the same example without it (log-ratio >= ln 10); 'forgot' = otherwise.
Writes sol_gpu/results/phase1_controlled/table4_logprob.md.
"""
import os
import json, math
from analyze_filler import load

RES = os.path.expanduser("~") + "/project/results/controlled"
MODELS = [("transformer", "Transformer"), ("gla", "GLA"), ("deltanet", "DeltaNet"), ("gdn", "GDN"),
          ("gdn_h3", "GDN hybrid 3:1"), ("gdn_h12", "GDN hybrid 12:1")]
T = math.log(10)
L = ["| model | K | acc | wrong | of wrong: >=10x more likely with def | of wrong: >=1000x | of wrong: forgot (<10x) | mean log-ratio, wrong examples |",
     "|---|---|---|---|---|---|---|---|"]
for t, lab in MODELS:
    d = list(load(f"{RES}/{t}.jsonl").values())
    for k in (0, 16, 32):
        a, b = f"def{k}", f"nodef{k}"
        rows = [r for r in d if a in r and b in r]
        wrong = [r for r in rows if not r[a]["prefix"]]
        lr = [r[a]["logprob_rest"] - r[b]["logprob_rest"] for r in wrong]
        rem = sum(x >= T for x in lr)
        rem3 = sum(x >= 3 * T for x in lr)
        L.append(f"| {lab} | {k} | {100*(len(rows)-len(wrong))/len(rows):.0f}% | {len(wrong)} | {100*rem/len(wrong):.0f}% | {100*rem3/len(wrong):.0f}% | "
                 f"{100*(len(wrong)-rem)/len(wrong):.0f}% | {sum(lr)/len(lr):.2f} |")
out = "\n".join(L)
open(os.path.expanduser("~") + "/project/sol_gpu/results/phase1_controlled/table4_logprob.md", "w").write(out + "\n")
print(out)
