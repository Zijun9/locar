# 跨文件名字补全测试集（xfile-names v1）

一个 Python 测试集，只测一种能力：**把只在仓库其他文件里出现过的名字，一字不差地补出来。**

每道题的 prompt 全是代码：前面是从仓库其他文件里取来的代码片段，后面是当前文件写到光标处的代码。模型从光标处接着写，
**它写出的第一个名字（标识符）和目标名字完全一致就算对。**

题目按两个维度划分，每个格子的题数相同：

- **补的是什么名字**：6 个类别（方法调用、属性、常量、关键字参数名、类名、函数名）
- **名字隔了多远**：3 个距离档（名字在片段里最后一次出现的位置到光标之间的 token 数）

**一共 3852 道题 = 6 类 × 3 档 × 每格 214 道**，来自 1448 个仓库。

它用来替代项目之前用的两个跨文件测试集（CrossCodeEval Python xfile 363 条、RepoBench Python cross-file-only
344 条）。旧的两个测试集把各种类型混在一起，每行只取第一个名字，而且有不少题里的"跨文件名字"其实是碰巧出现的
（见[为什么重做](#为什么重做)）。

## 1. 数据来源（引用）

| 来源 | 用了什么 | 许可证 |
|---|---|---|
| CrossCodeEval（Ding et al., NeurIPS 2023 Datasets and Benchmarks，[arXiv 2310.11248](https://arxiv.org/abs/2310.11248)，[github.com/amazon-science/cceval](https://github.com/amazon-science/cceval)） | Python `line_completion_rg1_bm25.jsonl`（2665 行，BM25 检索出的跨文件片段） | Apache-2.0 |
| RepoBench v1.1（Liu et al., ICLR 2024，[arXiv 2306.03091](https://arxiv.org/abs/2306.03091)，[github.com/Leolty/repobench](https://github.com/Leolty/repobench)，数据 [tianyang/repobench_python_v1.1](https://huggingface.co/datasets/tianyang/repobench_python_v1.1)） | Python `cross_file_first` 和 `cross_file_random`，长度档 2k–32k（共 13,940 条） | CC BY 4.0 |

两个数据集都沿用官方的 prompt 格式：

- CrossCodeEval：跨文件片段写成 `#` 注释，最多 512 个 token。
- RepoBench：`# Repo Name` 加上若干段 `# Path:` 代码片段；prompt 超长时从末尾删跨文件的行，直到放得下。

除此之外没有用别的数据。分词器用 m-a-p 1.3B 模型的分词器（`m-a-p/transformer_1.3B_baseline`，Llama 的
SentencePiece，词表 32k），2048 token 的长度上限和所有 token 数都按它计算。

**考虑过但没有用的数据集**：Long Code Arena project-level completion、RepoEval、M2RC-Eval、ExecRepoBench、
DevEval / EvoCodeBench、RepoQA、SAFIM。它们要么没有"跨文件单个名字"这种题目，要么需要执行代码来打分。以后某一类
题目不够时，Long Code Arena 是最合适的补充来源。

## 2. 题目格式

被测的是基座模型（不是对话模型），所以 prompt 里只有代码，没有文字指令：

```
# Repo Name: owner/project                         <- RepoBench 的开头（CrossCodeEval 是 "# Here are some
# Path: project/config.py                              relevant code fragments from other files of the repo:"）
class TrainConfig:
    hidden_size: int = 768
    ...
# Path: project/model.py
def build_encoder(cfg, num_layers, enc_dropout=0.1):
    ...

# Path: project/train.py                           <- 当前文件：import（目标名字已删掉）+ 代码
import torch
from project.model import build_encoder
...
    enc = build_encoder(cfg, 12, ⟨enc_dropout⟩=0.1)  <- prompt 停在目标名字前面
```

模型接着 prompt 往下写，写出的第一个标识符等于目标名字就算对。

**每道题都满足的条件：**

1. 目标名字作为代码里的标识符出现在跨文件片段中。只出现在路径、字符串或注释里的不算。
2. 目标名字不出现在 prompt 的当前文件部分，也不出现在答案行里它前面的位置。
   如果当前文件只是 **import** 了这个名字（`from project.model import build_encoder`），就把它从这条 import
   里删掉；删完 import 里没东西了，就整行删掉。这样模型只能从跨文件片段里抄，不能从 import 行抄。
3. 排除第三方库的名字。判断方法：名字来自的模块既不是相对导入，路径里也没有任何一段和本仓库的文件路径或仓库名对得上。
4. prompt 是官方 prompt 截到光标处。光标位置有两种：
   - 数据集原本的补全位置（`cut = official`）；
   - 同一个文件里更早的一行，这一行用到了跨文件片段里的名字（`cut = earlier_line`，只用于 RepoBench）。
     片段不变，当前文件部分截到这一行之前。
5. prompt 加目标名字不超过 2048 − 50 个 token；而且把目标名字接到 prompt 后面时，prompt 本身的分词不会改变。

**prompt 末尾的空格。** 用这个分词器时，以空格结尾的 prompt（如 `enc = `）末尾会多出一个孤立的 `▁` token；
而正常文本里这个空格是和下一个词合在一起的（`▁Foo`）。在这样的 prompt 后面生成，模型会处于训练中没见过的状态，
导致所有"跟在空格后面"的类别（类名、函数名、关键字参数名）吃亏，而"跟在点号后面"的类别（方法、属性）不受影响，
类别之间就没法公平比较。所以 `prompt` 去掉了末尾的空格和制表符，去掉的部分存在 `trailing_ws` 里：

- **生成式打分**：输入 `prompt`，看输出的第一个标识符；
- **teacher forcing 打分**：把 `prompt + trailing_ws + target` 放在一起分词。

## 3. 类别

| 类别 | 补全的位置 | 例子 |
|---|---|---|
| `method_call` 方法调用 | 对象上的 `x.名字(` | `CompressionSolver.⟨model_from_checkpoint⟩(cfg.ckpt, device=device)` |
| `attribute` 属性 | `x.名字`，后面不是调用（字段、属性、子模块） | `if 'zh_cn' == ServiceApiConfig.⟨prompt_language⟩:` |
| `constant` 常量 | 全大写的名字，单独出现或在点号后面（模块常量、枚举成员、类常量） | `ar_type=ARType.⟨PROGRAM⟩`、`channel[⟨SMAEV_POSSIBLE_VALUES⟩]` |
| `keyword_argument` 关键字参数名 | 调用里的 `f(..., 名字=` | `send_event(event, client=client, ⟨dvm_config⟩=config)` |
| `class_name` 类名 | 类：实例化、继承的基类、类型注解、`isinstance`、`raise` | `net = ⟨UnivariateDerNet⟩()`、`class ChatLLMSession(⟨ChatSession⟩):` |
| `function_call` 函数名 | 函数：`名字(` 或 `模块.名字(` | `chunks = ⟨chunk_nltk⟩(issue["body"])` |

**判定规则（按顺序）**：

1. `f(..., 名字=` → `keyword_argument`；
2. 跨文件片段里用 `class` 定义了这个名字 → `class_name`；
3. 名字全大写 → `constant`；
4. 名字是首字母大写的驼峰式 → `class_name`；
5. 在点号后面而且是调用：如果片段里用顶层 `def` 定义了它，或者点号前的对象是 import 进来的模块 → `function_call`，否则 → `method_call`；
6. 在点号后面但不是调用 → `attribute`；
7. 不在点号后面的调用 → `function_call`；
8. 都不是 → 去掉。

**作为噪音去掉的情况**（每种去掉了多少条见 `stats.json`）：

- 名字在答案行的字符串或注释里；这一行正在定义它（`def 名字` / `class 名字`）；它是等号左边起的新变量名；或者
  不属于任何类别；
- **通用名字**：在 3 个及以上不同仓库里都是候选的名字（`append`、`shape`、`get`、`device`、`Optional`、
  `dtype` 等）。这些是库名或约定俗成的名字，模型不看跨文件片段也能写出来；
- `def f(..., 名字=...)`：这是函数定义里的参数，不是调用时传的关键字参数；
- `self.名字 = ...`：这是在定义属性，不是在用跨文件的属性；
- `self.名字`，但跨文件片段里只有它的用法、没有定义：通常是当前类自己的成员，只是定义被截掉了，不是跨文件名字；
- 光标落在多行字符串（docstring）里面；
- `typing` 模块里的名字（`Type`、`Optional`、`List` 等）；
- 第三方库函数调用里的关键字参数名（如 sklearn 的 `LabelBinarizer(neg_label=...)`）。

| 去掉的原因 | 条数 |
|---|---|
| 字符串或注释里 / 等号左边的新变量 / 本行定义 / 不属于任何类别（分类前） | 15,334 |
| 通用名字（≥ 3 个仓库） | 6,315 |
| 光标在 docstring 里 | 444 |
| `self.名字 = ...` | 320 |
| 函数定义里的参数 | 135 |
| `self.名字` 且片段里只有用法 | 132 |
| 第三方库调用的关键字参数 | 74 |
| `typing` 名字 | 20 |

分类后共有 17,135 个候选，过滤后剩 9,695 个，再按"类别 × 距离档"抽样得到 3852 道题。

## 4. 距离分档

`distance_tokens` = 从目标名字在跨文件片段里**最后一次出现**的位置结束，到 prompt 结尾之间的 token 数。
这就是循环状态（recurrent state）需要把这个名字"带过去"的距离。

| 距离档 | `distance_tokens` | 每类题数 |
|---|---|---|
| 近 | < 800 | 214 |
| 中 | 800 – 1299 | 214 |
| 远 | ≥ 1300 | 214 |

分档边界按实际数据定，而不是取整数 512 / 1024。因为 prompt 最长 2048 token，名字到光标的距离大多在 600 到 1500 之间；
如果用 512 作为"近"的边界，方法调用只有 110 个候选，凑不满。800 和 1300 大致是各类别距离分布的三分位点，
能让每类的每一档都凑满 214 道。

抽样时每个格子内部还做了两点控制：

- 每个仓库在每个类别里最多 8 道题；同一行代码在同一类别里最多出 1 道题。
- 按来源轮流抽取（CrossCodeEval、RepoBench first、RepoBench random，以及官方光标 / 更早的行），让每个格子都尽量覆盖所有来源。

## 5. 数量

| 类别 | 题数 | 仓库数 | CrossCodeEval / RepoBench first / RepoBench random | 官方光标 / 更早的行 | 片段里有定义 | import 被删 | 名字 token 数（均值） | 距离中位数 | prompt 长度中位数 |
|---|---|---|---|---|---|---|---|---|---|
| 方法调用 `method_call` | 642 | 424 | 118 / 271 / 253 | 223 / 419 | 60% | 1 | 3.8 | 1071 | 1954 |
| 属性 `attribute` | 642 | 428 | 76 / 305 / 261 | 185 / 457 | 76% | 1 | 3.3 | 1043 | 1961 |
| 常量 `constant` | 642 | 320 | 20 / 339 / 283 | 244 / 398 | 84% | 252 | 5.4 | 1058 | 1737 |
| 关键字参数名 `keyword_argument` | 642 | 422 | 31 / 358 / 253 | 238 / 404 | 88% | 0 | 2.9 | 1086 | 1955 |
| 类名 `class_name` | 642 | 462 | 21 / 336 / 285 | 306 / 336 | 83% | 444 | 3.4 | 1088 | 1947 |
| 函数名 `function_call` | 642 | 489 | 94 / 304 / 244 | 341 / 301 | 91% | 324 | 5.2 | 1082 | 1685 |
| **合计** | **3852** | **1448** | 360 / 1913 / 1579 | 1537 / 2315 | 80% | 1022 | | | |

- "片段里有定义"：`block_kind` 以 `def_` 开头的比例，其余是片段里只有用法（`usage_only`）。
- "名字 token 数"包括名字前面被去掉的空格，所以跟在空格后面的类别会多 1 个左右。
- 旧 CrossCodeEval 跨文件测试集的 363 道题里，有 228 道原样保留在新测试集中（`in_old_cceval_set`）；其余的被上面的
  过滤规则去掉，或者在抽样时没有被抽中。

## 6. 字段（`data/xfile_names_v1.jsonl`）

| 字段 | 含义 |
|---|---|
| `id` | `xfn-<类别>-<编号>` |
| `category`、`distance_bin`、`distance_tokens` | 见上文 |
| `prompt`、`trailing_ws`、`target` | 模型输入（末尾空格已去掉）、去掉的空格、要补的名字 |
| `line_rest`、`gold_line` | 答案行里目标名字后面的部分；完整的答案行 |
| `source`、`cut`、`level`、`orig_id`、`repo` | 来源数据集（`cceval`、`repobench_cross_file_first`、`repobench_cross_file_random`）、光标类型（`official` 或 `earlier_line`）、RepoBench 长度档、在原数据集里的 id、仓库 |
| `block_kind` | 跨文件片段里给出的是这个名字的定义（`def_class`、`def_function`、`def_method`、`def_module_variable`、`def_class_attribute`、`def_self_attribute`、`def_parameter` 等），还是只有用法（`usage_only`） |
| `import_masked` | 是否从当前文件的 import 里删掉了这个名字 |
| `name_ntok` | 去掉末尾空格后的 prompt 之后、到目标名字结束为止的 token 数（空格 + 名字） |
| `prompt_tokens` | `prompt` 的 token 数 |
| `in_old_cceval_set` | 这道题是否就是旧 CrossCodeEval 跨文件测试集 363 条里的一条（光标位置和目标都相同） |

`data/item_ids.tsv`（在 git 里）列出了每一道题；完整的题目不放进 git，用下面的命令重新生成。

## 7. 构建方法

```bash
python benchmark/build.py \
  --cceval_dir <cceval>/python \
  --repobench_dir <放 cross_file_first-*.parquet 和 cross_file_random-*.parquet 的目录> \
  --tokenizer m-a-p/transformer_1.3B_baseline \
  --out benchmark/data
python benchmark/show_items.py benchmark/data/xfile_names_v1.jsonl --category constant --n 20   # 人工抽查
```

- `<cceval>` 是解压 CrossCodeEval 仓库里 `data/crosscodeeval_data.tar.xz` 得到的目录；RepoBench 的 parquet 文件从上面的 HuggingFace 链接下载。
- 依赖：`transformers`、`pandas`、`pyarrow`、`tree_sitter`、`tree_sitter_python`。不需要模型，也不需要 GPU；在笔记本 CPU 上大约 10 分钟。
- `--reuse_candidates`：直接从已有的 `candidates.jsonl` 重新抽样，不再重新抽取候选。
- 其他选项：`--per_category`（642，平均分到各距离档）、`--distance_bins`（`800,1300`）、`--repo_cap`（每个仓库在每个类别里最多 8 条）、`--generic_repos`（3）、`--max_earlier`（每条 RepoBench 题最多取 12 个更早的行）、`--seed`（0）。
- 输出：`candidates.jsonl`（全部候选，36,449 行）、`xfile_names_v1.jsonl`（测试集）、`item_ids.tsv`、`stats.json`。

## 为什么重做

用同一套标注代码统计旧的两个测试集（2026-11-15）：

- **CrossCodeEval xfile（363 条）**：全部是点号后面的成员名（`x.名字`，其中 77% 是方法调用），因为
  CrossCodeEval 的光标恰好停在 `x.` 后面。而且只有 23% 的检索片段里有这个名字的定义，其余的片段里只是别处用了同一个成员。
- **RepoBench cross-file-only（344 条）**：类型混杂（方法调用 24%、关键字参数名 23%、属性 19% 等），而且大约 31%
  是碰巧命中：起了个新的局部变量、名字恰好和片段里的一样（20%）；名字在字符串或注释里（7%）；这一行正在定义这个名字（5%）。
- **两个测试集里实际上都没有类名和普通函数名**：当前文件都是按名字 import 它们的，旧的"当前文件里不能出现"规则把它们全排除了。
  现在把 import 里的名字删掉，就能保留这两类。

## 局限

- 类别标签由规则和 tree-sitter 在代码片段上判断，不是用类型检查器。人工抽查大多是对的，但仍会有一部分标错（比如通过模块别名调用的方法）。
- `earlier_line` 题目用的片段是为同一文件里更靠后的一行检索的。代码本身是真实的，但检索并不是针对这一行做的。
- 各类别的名字长度（`name_ntok`）和来源比例不完全一样。报告每类结果时，要以同组的 Transformer 作为参照，并跑一遍无上下文的版本，看每类有多容易被猜中。
- 只有 Python，只用了一个分词器。换分词器后，因为长度预算和"分词边界干净"的规则，题目集合会略有不同。
