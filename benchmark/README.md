# xfile-names v1: a cross-file name completion benchmark

[中文说明](README.zh.md)

A Python benchmark that tests one ability: **completing, exactly, a name that appears only in other files of the
repository.**

Each prompt is code only: code snippets retrieved from other files of the repository, followed by the current file up to
the cursor. The model continues from the cursor, and **an item counts as correct when the first name (identifier) it
writes equals the target name.**

Items are split along two axes, with the same number of items in every cell:

- **What kind of name**: 6 categories (method call, attribute, constant, keyword argument, class name, function name)
- **How far away the name is**: 3 distance bins (tokens between the name's last occurrence in the snippets and the
  cursor)

**3852 items in total = 6 categories × 3 bins × 214 items per cell**, from 1448 repositories.

It replaces the two cross-file test sets used earlier in this project (CrossCodeEval Python cross-file-only, 363 items,
and RepoBench Python cross-file-only, 344 items). Those mix all kinds of names, take only the first name of each line,
and many of their "cross-file names" occur in the snippets by coincidence (see [Why a new set](#why-a-new-set)).

Built by Feiyang Zhou.

## 1. Sources

| source | what is used | license |
|---|---|---|
| CrossCodeEval (Ding et al., NeurIPS 2023 Datasets and Benchmarks, [arXiv 2310.11248](https://arxiv.org/abs/2310.11248), [github.com/amazon-science/cceval](https://github.com/amazon-science/cceval)) | Python `line_completion_rg1_bm25.jsonl` (2665 lines, BM25-retrieved cross-file snippets) | Apache-2.0 |
| RepoBench v1.1 (Liu et al., ICLR 2024, [arXiv 2306.03091](https://arxiv.org/abs/2306.03091), [github.com/Leolty/repobench](https://github.com/Leolty/repobench), data [tianyang/repobench_python_v1.1](https://huggingface.co/datasets/tianyang/repobench_python_v1.1)) | Python `cross_file_first` and `cross_file_random`, length levels 2k–32k (13,940 items) | CC BY 4.0 |

Both keep the official prompt format:

- CrossCodeEval: cross-file snippets written as `#` comments, at most 512 tokens.
- RepoBench: `# Repo Name` followed by `# Path:` snippets; when the prompt is too long, cross-file lines are removed
  from the end until it fits.

No other data is used. Token counts and the 2048-token limit use the tokenizer of the m-a-p 1.3B models
(`m-a-p/transformer_1.3B_baseline`, Llama SentencePiece, 32k vocabulary).

**Considered but not used**: Long Code Arena project-level completion, RepoEval, M2RC-Eval, ExecRepoBench,
DevEval / EvoCodeBench, RepoQA, SAFIM. They either have no "single cross-file name" items or need code execution for
scoring. If a category runs short later, Long Code Arena is the best extra source.

## 2. Item format

The models tested are base models (not chat models), so the prompt is code only, with no instructions:

```
# Repo Name: owner/project                         <- RepoBench header (CrossCodeEval: "# Here are some
# Path: project/config.py                              relevant code fragments from other files of the repo:")
class TrainConfig:
    hidden_size: int = 768
    ...
# Path: project/model.py
def build_encoder(cfg, num_layers, enc_dropout=0.1):
    ...

# Path: project/train.py                           <- current file: imports (target name removed) + code
import torch
from project.model import build_encoder
...
    enc = build_encoder(cfg, 12, ⟨enc_dropout⟩=0.1)  <- the prompt stops before the target name
```

The model continues the prompt; the item is correct when its first identifier equals the target name.

**Every item satisfies:**

1. The target appears as an identifier in code in the cross-file snippets. Appearing only in a path, a string or a
   comment does not count.
2. The target does not appear in the current-file part of the prompt, nor earlier in the answer line.
   If the current file only **imports** the name (`from project.model import build_encoder`), the name is removed from
   that import; if the import becomes empty, the whole line is removed. The model can then copy the name only from the
   snippets, not from an import line.
3. Names from third-party libraries are excluded: the module the name comes from is not a relative import, and no part
   of its path matches a file path in the repository or the repository name.
4. The prompt is the official prompt cut at the cursor. There are two kinds of cursor:
   - the dataset's own completion point (`cut = official`);
   - an earlier line of the same file that uses a name from the snippets (`cut = earlier_line`, RepoBench only).
     The snippets stay the same; the current file is cut before that line.
5. Prompt plus target fit in 2048 − 50 tokens, and appending the target does not change how the prompt itself is
   tokenized.

**Trailing whitespace.** With this tokenizer, a prompt that ends in a space (such as `enc = `) ends in a lone `▁` token,
while in normal text the space is merged into the next word (`▁Foo`). Generating after such a prompt puts the model in a
state it did not see in training, which hurts every category that follows a space (class names, function names, keyword
arguments) but not those that follow a dot (methods, attributes), so categories would not be comparable. `prompt`
therefore has its trailing spaces and tabs removed, and they are kept in `trailing_ws`:

- **generation scoring**: feed `prompt`, check the first identifier of the output;
- **teacher-forced scoring**: tokenize `prompt + trailing_ws + target` together.

## 3. Categories

| category | completion site | example |
|---|---|---|
| `method_call` | `x.name(` on an object | `CompressionSolver.⟨model_from_checkpoint⟩(cfg.ckpt, device=device)` |
| `attribute` | `x.name` not followed by a call (field, property, submodule) | `if 'zh_cn' == ServiceApiConfig.⟨prompt_language⟩:` |
| `constant` | an all-caps name, alone or after a dot (module constant, enum member, class constant) | `ar_type=ARType.⟨PROGRAM⟩`, `channel[⟨SMAEV_POSSIBLE_VALUES⟩]` |
| `keyword_argument` | `f(..., name=` in a call | `send_event(event, client=client, ⟨dvm_config⟩=config)` |
| `class_name` | a class: instantiation, base class, type annotation, `isinstance`, `raise` | `net = ⟨UnivariateDerNet⟩()`, `class ChatLLMSession(⟨ChatSession⟩):` |
| `function_call` | a function: `name(` or `module.name(` | `chunks = ⟨chunk_nltk⟩(issue["body"])` |

**Labelling rules (in order):**

1. `f(..., name=` → `keyword_argument`;
2. the snippets define the name with `class` → `class_name`;
3. the name is all caps → `constant`;
4. the name is CamelCase with a leading capital → `class_name`;
5. after a dot and called: if the snippets define it with a top-level `def`, or the object before the dot is an
   imported module → `function_call`, otherwise → `method_call`;
6. after a dot and not called → `attribute`;
7. called, not after a dot → `function_call`;
8. none of the above → dropped.

**Dropped as noise** (counts per reason are in `stats.json`):

- the name is in a string or comment of the answer line; the line defines it (`def name` / `class name`); it is a new
  variable on the left of `=`; or it fits no category;
- **generic names**: names that are candidates in 3 or more different repositories (`append`, `shape`, `get`,
  `device`, `Optional`, `dtype`, …). These are library or conventional names a model can write without the snippets;
- `def f(..., name=...)`: a parameter in a function definition, not a keyword argument in a call;
- `self.name = ...`: defines an attribute rather than using a cross-file one;
- `self.name` when the snippets contain only uses and no definition: usually a member of the current class whose
  definition was cut off, not a cross-file name;
- the cursor is inside a multi-line string (docstring);
- names from the `typing` module (`Type`, `Optional`, `List`, …);
- keyword-argument names in calls to third-party functions (such as sklearn's `LabelBinarizer(neg_label=...)`).

| reason dropped | items |
|---|---|
| in a string or comment / new variable left of `=` / defined on this line / no category (before labelling) | 15,334 |
| generic name (≥ 3 repositories) | 6,315 |
| cursor inside a docstring | 444 |
| `self.name = ...` | 320 |
| parameter in a function definition | 135 |
| `self.name` with only uses in the snippets | 132 |
| keyword argument of a third-party call | 74 |
| `typing` name | 20 |

After labelling there are 17,135 candidates, 9,695 after filtering, and 3852 items after sampling by
category × distance bin.

## 4. Distance bins

`distance_tokens` = the number of tokens from the end of the target's **last occurrence** in the snippets to the end of
the prompt. This is how far the recurrent state has to carry the name.

| bin | `distance_tokens` | items per category |
|---|---|---|
| near | < 800 | 214 |
| middle | 800 – 1299 | 214 |
| far | ≥ 1300 | 214 |

The bin edges follow the data rather than round numbers such as 512 / 1024. Prompts are at most 2048 tokens, so most
distances fall between 600 and 1500; with 512 as the "near" edge, method calls would have only 110 candidates. 800 and
1300 are roughly the tertiles of the per-category distance distributions and fill every cell with 214 items.

Within each cell, sampling also:

- takes at most 8 items per repository per category, and at most 1 item per code line per category;
- rotates over sources (CrossCodeEval, RepoBench first, RepoBench random, and official cursor / earlier line) so that
  every cell covers all sources as far as possible.

## 5. Counts

| category | items | repositories | CrossCodeEval / RepoBench first / RepoBench random | official cursor / earlier line | definition in snippets | import masked | name tokens (mean) | median distance | median prompt length |
|---|---|---|---|---|---|---|---|---|---|
| `method_call` | 642 | 424 | 118 / 271 / 253 | 223 / 419 | 60% | 1 | 3.8 | 1071 | 1954 |
| `attribute` | 642 | 428 | 76 / 305 / 261 | 185 / 457 | 76% | 1 | 3.3 | 1043 | 1961 |
| `constant` | 642 | 320 | 20 / 339 / 283 | 244 / 398 | 84% | 252 | 5.4 | 1058 | 1737 |
| `keyword_argument` | 642 | 422 | 31 / 358 / 253 | 238 / 404 | 88% | 0 | 2.9 | 1086 | 1955 |
| `class_name` | 642 | 462 | 21 / 336 / 285 | 306 / 336 | 83% | 444 | 3.4 | 1088 | 1947 |
| `function_call` | 642 | 489 | 94 / 304 / 244 | 341 / 301 | 91% | 324 | 5.2 | 1082 | 1685 |
| **total** | **3852** | **1448** | 360 / 1913 / 1579 | 1537 / 2315 | 80% | 1022 | | | |

- "Definition in snippets": share of items whose `block_kind` starts with `def_`; the rest have only uses in the
  snippets (`usage_only`).
- "Name tokens" includes the space removed before the name, so categories that follow a space have about one more.
- Of the 363 items of the old CrossCodeEval cross-file-only set, 228 are kept unchanged (`in_old_cceval_set`); the rest
  were removed by the filters above or not drawn in sampling.

## 6. Fields (`data/xfile_names_v1.jsonl`)

| field | meaning |
|---|---|
| `id` | `xfn-<category>-<number>` |
| `category`, `distance_bin`, `distance_tokens` | see above |
| `prompt`, `trailing_ws`, `target` | model input (trailing whitespace removed), the removed whitespace, the name to complete |
| `line_rest`, `gold_line` | the rest of the answer line after the target; the full answer line |
| `source`, `cut`, `level`, `orig_id`, `repo` | source dataset (`cceval`, `repobench_cross_file_first`, `repobench_cross_file_random`), cursor kind (`official` or `earlier_line`), RepoBench length level, id in the source dataset, repository |
| `block_kind` | whether the snippets give the name's definition (`def_class`, `def_function`, `def_method`, `def_module_variable`, `def_class_attribute`, `def_self_attribute`, `def_parameter`, …) or only uses it (`usage_only`) |
| `import_masked` | whether the name was removed from an import of the current file |
| `name_ntok` | tokens after the stripped prompt up to the end of the target (space + name) |
| `prompt_tokens` | tokens in `prompt` |
| `in_old_cceval_set` | whether the item is one of the 363 items of the old CrossCodeEval cross-file-only set (same cursor and target) |

`data/item_ids.tsv` lists every item. The full items are not in git; rebuild them with the command below.

## 7. Building the set

```bash
python benchmark/build.py \
  --cceval_dir <cceval>/python \
  --repobench_dir <directory with cross_file_first-*.parquet and cross_file_random-*.parquet> \
  --tokenizer m-a-p/transformer_1.3B_baseline \
  --out benchmark/data
python benchmark/show_items.py benchmark/data/xfile_names_v1.jsonl --category constant --n 20   # hand check
```

- `<cceval>` is the directory obtained by extracting `data/crosscodeeval_data.tar.xz` from the CrossCodeEval
  repository; the RepoBench parquet files come from the Hugging Face link above.
- Requires `transformers`, `pandas`, `pyarrow`, `tree_sitter`, `tree_sitter_python`. No model and no GPU; about 10
  minutes on a laptop CPU.
- `--reuse_candidates`: resample from an existing `candidates.jsonl` without extracting candidates again.
- Other options: `--per_category` (642, split evenly over the bins), `--distance_bins` (`800,1300`), `--repo_cap`
  (at most 8 per repository per category), `--generic_repos` (3), `--max_earlier` (at most 12 earlier lines per
  RepoBench item), `--seed` (0).
- Outputs: `candidates.jsonl` (all candidates, 36,449 lines), `xfile_names_v1.jsonl` (the benchmark),
  `item_ids.tsv`, `stats.json`.

## Why a new set

Labelling the two old test sets with the same code (2026-11-15):

- **CrossCodeEval cross-file-only (363 items)**: all are member names after a dot (`x.name`, 77% of them method
  calls), because CrossCodeEval's cursor stops right after `x.`. Only 23% of the retrieved snippets contain a
  definition of the name; the rest only use the same member elsewhere.
- **RepoBench cross-file-only (344 items)**: mixed kinds (method calls 24%, keyword arguments 23%, attributes 19%, …),
  and about 31% are coincidental hits: a new local variable that happens to share a name with the snippets (20%), the
  name inside a string or comment (7%), or the line defining the name (5%).
- **Neither old set contains class names or plain function names in practice**: the current file imports them by name,
  and the old rule "not in the current file" excluded all of them. Removing the name from the import keeps these two
  categories.

## Limitations

- Category labels come from rules and tree-sitter on code snippets, not from a type checker. Hand checks were mostly
  correct, but some labels are wrong (for example, methods called through a module alias).
- `earlier_line` items use snippets retrieved for a later line of the same file. The code is real, but the retrieval was
  not done for that line.
- Name lengths (`name_ntok`) and source mix differ across categories. When reporting per-category results, use the
  same group's Transformer as the reference and run a no-context version to see how guessable each category is.
- Python only, one tokenizer. With another tokenizer the item set would differ slightly, because of the length budget
  and the clean-tokenization rule.
