# Long Code Arena as a third benchmark for the cross-file name gap

Date: 2026-11-15 (UTC). State: complete. All 24 jobs of `tpu/queues/lca.txt` ran on 2026-11-15/16 (UTC) on the TPU v4-8; results below.

Question. Do the cross-file-only name gap and the cache read-out hold on a benchmark that other people built from other repositories, where the target is not chosen by looking at our own retrieved block?

Why this benchmark. Long Code Arena, project-level code completion (JetBrains Research, arXiv 2406.11612, Hugging Face `JetBrains-Research/lca-project-level-code-completion`, Apache-2.0): single-line completion in Python, 908 completion files with 32,803 completion lines in four splits by repository size, and the full repository snapshot for each file. Every completion line carries the authors' category (inproject = the line uses a function or class of the repository, infile, committed, common, non-informative, random). It ships no retrieved context. Alternatives looked at and not taken: RepoEval API-level (8 repositories), CrossCodeEval TypeScript / C# (Java gave 21 cross-file-only items), M2RC-Eval (500 test items per language), function-level sets scored by execution (floor for these models), LiveCodeBench (no cross-file context).

Design. `tpu/build_lca_cceval.py` converts the dataset to the CrossCodeEval line-completion format, so it runs through the existing code as one more CrossCodeEval language: `--lang lca` in `tpu/tf_eval.py`, `tpu/fix_eval.py` and `tpu/run_gate.py` reads `$CCEVAL_DIR/lca/`. Prompt format, 512-token block budget, 2048-token limit, metrics and buckets are those of CrossCodeEval.

- Target name of a completion line: the first NAME token of the line (Python tokenizer, so not in strings or comments) that is defined with def / class in another .py file of the repository snapshot, is not defined in the completion file, is not a keyword, a builtin or an attribute of a builtin type (get, add, items, ...), and is not on an import statement. Lines without such a token give no item.
- As in CrossCodeEval, the prompt ends right before the target name and the ground truth is the rest of the statement.
- Cross-file block: the CrossCodeEval RG-1 BM25 recipe (amazon-science/cceval `prompt_builder`): other .py files ordered by path distance, 10-line non-overlapping chunks without empty lines, the first 1000 chunks ranked, query = the last 10 non-empty prompt lines, BM25Okapi, for each hit the chunk that follows it, top 5. Two differences from the recipe: BM25 tokens are `\w+` matches without nltk's word_tokenize in front, and BM25Okapi is reimplemented in the script (`tpu/test_build_lca.py` checks it against rank_bm25: identical scores).

Selection. The target rule, the exclusion lists and the retrieval recipe are fixed in the script and use no model output and no information about the retrieved block. The read-out uses the CrossCodeEval Python layers and settings without a re-pick, as for Java.

Counts (`tpu/lca_ids.py`, m-a-p tokenizer, prompts from `bench_eval.cceval_items`):

| | items | name only in the cross-file block | name in file | name not in prompt | one-token name (no prefix metric) |
|---|---|---|---|---|---|
| all | 7991 | 604 | 3075 | 756 | 3556 |
| small_context | 90 | 4 | 44 | 6 | 36 |
| medium_context | 2265 | 185 | 1113 | 219 | 748 |
| large_context | 2644 | 227 | 909 | 282 | 1226 |
| huge_context | 2992 | 188 | 1009 | 249 | 1546 |

The 7991 items come from 202 repositories and 685 completion files; every item has a cross-file block. The 604 cross-file-only items come from 141 repositories and 259 files (the three largest repositories hold 12%, the largest file 17 items). For comparison: CrossCodeEval Python 363, RepoBench 344. Of the 604, 528 carry the dataset's own inproject label, 67 committed and 9 non-informative; none comes from a line the authors labelled infile, common or random. 5810 of the 7991 prompts fall in the 2048-token bucket.

What is in git: the converter, its test, the id lists (`results_tpu/lca_ids/xfile.txt`, and `eval.txt` = the 604 plus 1000 in-file and all 756 not-in-prompt items, md5-ordered, for the read-out and its harm check), the queue (`tpu/queues/lca.txt`) and the analysis (`tpu/analyze_lca.py` -> `results_tpu/buckets_lca.md`). The data files are not in git. They are already built (all four splits); an account without them copies the two files of `$CCEVAL_DIR/lca/` (about 300 MB) and rebuilds with the commands at the top of the queue file only if it cannot copy.

Runs (`tpu/queues/lca.txt`, all done, none failed): (1) the 604 cross-file-only items for the eight m-a-p models with and without the block; (2) all 7991 items with the block for the Transformer, GDN and DeltaNet, for the other two buckets; (3) the cache read-out on GDN and DeltaNet (both Sol picks) against the same-path plain on the 2360 items of `eval.txt`, after the gate shares. No item is scored twice: jobs skip ids already in their output, and the (2) runs start from the (1) rows of the same model.

Raw outputs. The per-item rows, gate shares and logs (24 MB) are not released; with them, `tpu/analyze_lca.py` and `tpu/qual_lca.py` rebuild the tables. The source data is Hugging Face `JetBrains-Research/lca-project-level-code-completion` at revision `1cdf62335c3c30b3b887498fdf2127e39e01b785`; rebuild the converted set with `tpu/build_lca_cceval.py`.

Caveats.
- A name that is defined somewhere else in the repository can still be an unrelated attribute or keyword argument with the same name at the call site; the rule cannot tell. The 2+ token filter of the prefix metric removes most short generic names.
- Items of one repository are not independent. `analyze_lca.py` reports the cross-file-only gap with a bootstrap over repositories next to the one over items.
- The keyword / builtin lists and the tokenizer are those of the Python that runs the converter (3.10 on the VM); from 3.12 names inside f-strings would become targets too.
- For the huge split only the 1000 chunks of the nearest files are ranked, as the recipe does for every repository.

- Generation metrics (`qual_lca.py` section 1, the read-out table) are diluted by prompts that end in a space: 203 of the 604 cross-file-only prompts stop after `= ` or similar, so the generation has to start the name without its usual leading space, and every model mostly writes no identifier there (53-64%, against about 1% for the other prompts). The prefix metric is not affected (the first name token is given). The read-out table reports both subsets. Moving the trailing whitespace into the ground truth in the converter would avoid this; it was left unchanged so that all runs share one prompt set.
- The read-out pass check runs over `eval.txt`, which over-weights cross-file items (604 of 2360, against 604 of the 4435 multi-token items). Reweighted to the dataset's bucket mix, the all-item ES change is +0.9 for GDN and +0.1 for DeltaNet (point estimates). One-token names (3556 items) are not in `eval.txt`; the read-out's effect on them is not measured.
- Run note: `--xla_cache` does not work with torch_xla 2.9 / libtpu 0.0.21 (every load fails with "Deserializing serialized executable not supported"; repeat jobs were not faster) and the cache reached 35 GB in /dev/shm before it was removed from the remaining jobs.

Results (`results_tpu/buckets_lca.md`, `results_tpu/qual_lca.md`; prefix metric unless stated, paired bootstrap 95% CIs).

Gap, cross-file-only names (604 items, 141 repositories), difference to the Transformer (81.3): GLA 25.2 (-56.1 [-60.1, -52.0]), DeltaNet 57.9 (-23.3 [-27.5, -19.2]), GDN 55.6 (-25.7 [-29.8, -21.9]); hybrids 3-1 -1.8 [-4.6, +1.2], 6-1 -0.5 [-3.5, +2.5], 12-1 -4.0 [-7.3, -0.7], 24-1 -5.3 [-8.4, -2.2]. The CIs over repositories are within one point of those over items. The pure models' gaps are larger than on CrossCodeEval Python (GLA -41.6, DeltaNet -17.6, GDN -17.4). Without the block every model scores 16.6-24.2 on these items (Transformer 21.5).

Other buckets (all 7991 items with the block): name in the file DeltaNet -6.6 [-7.8, -5.3], GDN -7.5 [-8.8, -6.2]; name not in the prompt +0.7 [-1.7, +3.2], +2.1 [-0.1, +4.2]. The gap is three to four times larger for cross-file names than for in-file names, and absent when the name is not in the prompt.

Cache read-out (CrossCodeEval Python layers and settings, no re-pick; first identifier of the generation against the same-path plain, 2360 items): GDN cross-file +17.2 [+13.9, +20.7] (17.7 -> 34.9), in-file -0.5 [-2.4, +1.3], not in prompt -0.4 [-1.1, +0.1], all-item ES +1.3 [+0.8, +1.9]: pass. DeltaNet (Sol picks, md5 split) cross-file +16.1 [+12.7, +19.5], in-file -0.6 [-2.4, +1.3], not in prompt -1.5 [-2.5, -0.5], all-item ES +0.5 [-0.1, +1.1]: pass (it fails on CrossCodeEval, all-item ES -0.8 [-1.4, -0.2]). On the 401 cross-file prompts that do not end in a space: GDN 24.9 -> 49.8 (+24.9 [+20.2, +29.7]), DeltaNet 26.2 -> 49.4; the Transformer generates the name on 57.1% of them (tf_eval), so the read-out closes about three quarters of the generation gap there.

What the models write instead (`qual_lca.py`, greedy generation, the 245 items whose name the Transformer generates): GLA, DeltaNet and GDN write a name from the file 29-46% of the time (often the most recent similar pattern, e.g. `TaskDone()` copied from the line above instead of `PostRanking` from the block) and a name found nowhere in the prompt 20-30%; another name from the block at most 3%. About 60% of their wrong answers are the same identifier they write without the block, and a third to two fifths are near misses (`get_input` for `get_inputs`, `bind_value` for `bind_value_to`, `RateSummaryPayload` for `RatingReactionPayload`). By item property: in the 353 items where the block contains the cursor line's text followed by the name (a verbatim match), the Transformer scores 89.2 against 69.7 without such a match, while GDN scores 56.9 against 53.8 and GLA 23.5 against 27.6; the hybrids gain like the Transformer (3-1: 88.1 against 67.0). Names of 4+ tokens: GDN 45.3 against about 66 for 2-3 tokens (Transformer about 80 throughout). Distance from the last mention: GLA falls from 50.0 (<= 512 tokens, 40 items) to 22.0 (> 1536); DeltaNet and GDN fall by 9-11 points; the Transformer is flat.
