"""If fla-hub DeltaNet 1.3B shows a CI-clear xfile first-id gain (pre-approved rule), queue the 2.7B runs."""
import hashlib, json, os, random, sys, torch
sys.path.insert(0, os.path.expanduser("~/code-attn-analysis/tpu"))
from analyze_fix import R, bucket, first, rows
md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
t = "fh_deltanet_1.3b"
load = lambda t, s: rows(os.path.join(R, "bench_fix", f"{t}_vwbb_{s}.jsonl"))
tf = rows(os.path.join(R, "bench", f"{t}_cceval_ctx_full.jsonl"))
pp, h0, h1 = load(t, "plainpath"), load(t, "retpick_h0"), load(t, "retpick_h1")
p1 = {i: (h1[i] if md5(i) == 0 else h0[i]) for i in set(h0) & set(h1)}
ids = [i for i in pp if i in p1 and i in tf and tf[i].get("name") and bucket(tf[i]) == "ctx"]
d = [first(p1[i]["pred"], tf[i]["name"]) - first(pp[i]["pred"], tf[i]["name"]) for i in ids]
rng = random.Random(0); bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(2000))
lo = bs[50]
print(f"1.3B xfile first-id {sum(d)/len(d):+.1f} lower {lo:+.1f} n {len(ids)}")
if lo <= 0:
    print("no CI-clear gain: 2.7B not queued"); sys.exit(0)
t2 = "fh_deltanet_2.7b"
res = torch.load(os.path.join(R, "retention", f"{t2}.pt"), weights_only=False)
lab = {}
for l in open(os.path.join(R, "bench", f"{t2}_cceval_ctx_full.jsonl")):
    r = json.loads(l)
    if r.get("prefix") is not None: lab[r["id"]] = int(not r["prefix"])
res = [x for x in res if x["id"] in lab]
picks = {}
for h in (0, 1):
    sub = [x for x in res if md5(x["id"]) == h]
    share = torch.stack([torch.stack([L["share"] for L in x["layers"]]).max(-1).values for x in sub])
    y = torch.tensor([lab[x["id"]] for x in sub]).bool()
    picks[h] = sorted(torch.topk(share[~y].mean(0) - share[y].mean(0), 5).indices.tolist())
print("2.7B picks", picks)
X = "--xla_cache /dev/shm/cs239s20/xla_cache"
F = f"python tpu/fix_eval.py --model fla-hub/delta_net-2.7B-100B --tag {t2} --mode vwbb --tau 0.5 --m 64 --max_cache 2048 --only_ids results_tpu/p1cad_ids/sol1857.txt"
j = lambda s: ",".join(map(str, s))
lines = ["# fla-hub DeltaNet 2.7B read-out (1.3B gain was CI-clear); layers from retention on md5 halves",
         "until [ -f results_tpu/gate/fh_deltanet_2.7b.pt ]; do sleep 60; done",
         f"{F} --layers {j(picks[0])} --tau 2.0 --suffix _plainpath {X}",
         f"{F} --layers {j(picks[0])} --suffix _retpick_h0 {X}", f"{F} --layers {j(picks[1])} --suffix _retpick_h1 {X}"]
q = os.path.expanduser("~/code-attn-analysis/tpu/queues/map13.txt"); L = open(q).read().split("\n")
while L and not L[-1].strip(): L.pop()
if not any("fh_deltanet_2.7b --mode vwbb" in l for l in L):
    L += lines; open(q + ".tmp", "w").write("\n".join(L) + "\n"); os.replace(q + ".tmp", q)
json.dump({"picks": picks}, open(os.path.join(R, "flahub27_picks.json"), "w"))
