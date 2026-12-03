# LLM Quantization

Compares Qwen2.5-1.5B-Instruct at fp16, int8 and int4 on Apple Silicon (MLX), then scores the answers with an LLM judge.

## Project structure

```
.
├── Makefile           # download, convert-*, generate-* targets
├── evaluate.py        # runs the questions on every model -> results/results.csv
├── judge.py           # LLM-as-judge via OpenRouter -> results/eval-result.csv
├── data/
│   └── questions.json # 60 questions with expected answers, 6 categories
├── results/
│   ├── results.csv    # raw answers and latency per model
│   └── eval-result.csv # results.csv plus score (1-10) and reason
├── .env.example       # template for OPENROUTER_API_KEY
├── .envrc             # direnv: activates .venv on cd
├── pyproject.toml     # dependencies (uv)
└── models/            # downloaded and converted weights (git-ignored)
    ├── qwen-original/
    ├── qwen-fp16/
    ├── qwen-int8/
    └── qwen-int4/
```

Pipeline: `download` → `convert-*` → `evaluate.py` → `judge.py`.

## 1. Install

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
source .venv/bin/activate   # puts hf and mlx_lm.* on PATH for make
```

With [direnv](https://direnv.net/), run `direnv allow` once and `.envrc` activates the environment automatically.

## 2. Download the model

```sh
make download   # -> models/qwen-original
```

## 3. Convert and quantize

```sh
make convert-fp16   # -> models/qwen-fp16
make convert-int8   # -> models/qwen-int8
make convert-int4   # -> models/qwen-int4
```

`mlx_lm.convert` will not overwrite an existing output folder; delete it first to re-run.

Optional smoke test:

```sh
make generate-int4 PROMPT="What is quantization?"
```

## 4. Evaluate

Runs every question in `data/questions.json` against all three models and records answers and latency.

```sh
python evaluate.py   # -> results/results.csv
```

## 5. Judge

Scores each answer 1-10 against the expected answer in `data/questions.json`, via OpenRouter.

```sh
cp .env.example .env   # then set OPENROUTER_API_KEY
python judge.py        # -> results/eval-result.csv
```

The judge model defaults to `openrouter/free`; set `JUDGE_MODEL` to pin one model so all precisions are graded by the same judge.

## Results

60 questions × 3 precisions = 180 answers, generated on an Apple M1 Pro (16 GB) with `max_tokens=128`. Each answer was scored 1–10 against the reference in `data/questions.json` (scored by Claude Code directly, not by `judge.py`). Full per-answer scores and reasons are in `results/eval-result.csv`.

### At a glance

```mermaid
xychart-beta
    title "Mean quality score (1-10)"
    x-axis [fp16, int8, int4]
    y-axis "Score" 0 --> 10
    bar [7.53, 7.62, 7.18]
```

```mermaid
xychart-beta
    title "Generation speed (median tokens/s)"
    x-axis [fp16, int8, int4]
    y-axis "Tokens/s" 0 --> 120
    bar [47.3, 78.1, 100.2]
```

```mermaid
xychart-beta
    title "Model size on disk (GB)"
    x-axis [fp16, int8, int4]
    y-axis "GB" 0 --> 3
    bar [2.9, 1.5, 0.84]
```

### Summary

| Precision | Size on disk | Mean score | Scored ≥ 8 | Scored ≤ 4 | Median latency | Speed vs fp16 |
|---|---|---|---|---|---|---|
| fp16 | 2.9 GB | 7.53 | 37 / 60 | 7 | 2.64 s | 1.0× |
| **int8** | **1.5 GB** | **7.62** | 36 / 60 | 6 | 1.60 s | **1.65×** |
| int4 | 0.84 GB | 7.18 | 31 / 60 | 11 | 1.24 s | 2.1× |

Median latency is per question. Throughput and truncation are measured below from `results/results.csv`.

### Throughput and truncation

Output tokens counted with the Qwen tokenizer over the raw answers and latencies in `results/results.csv`.

| Precision | Median tokens/s | Total time (60 Qs) | Worst latency | Answers hitting 128-token cap |
|---|---|---|---|---|
| fp16 | 47.3 | 116.4 s | 3.29 s | 32 / 60 |
| int8 | 78.1 (1.65×) | 71.4 s | 3.22 s | 32 / 60 |
| int4 | 100.2 (2.1×) | 55.5 s | 1.48 s | 35 / 60 |

Answers hitting the cap, by category (fp16 / int8 / int4): coding 10/9/10, factual 8/8/10, reasoning 8/8/8, mathematics 5/6/6, instruction_following 1/1/1, summarization 0/0/0.

- **Speed-up is per token, not from shorter answers.** All three precisions write about the same length (mean 88–91 tokens), so the gains come purely from faster decoding of smaller weights.
- **int4 halves worst-case latency** (1.48 s vs 3.29 s), which matters more than the median for interactive use.
- **The 128-token cap shaped this benchmark.** Over half of all answers were cut off, including 8 of 10 reasoning answers for every precision. Most capped coding and factual answers had already delivered the substance, so capped and complete answers score almost the same overall (7.50 vs 7.57 for fp16). Reasoning is the exception: answers were cut off before the final result.

### Score by category

| Category | fp16 | int8 | int4 |
|---|---|---|---|
| coding | 8.9 | 9.1 | 8.1 |
| factual | 8.4 | 8.3 | 7.3 |
| mathematics | 8.8 | 8.8 | 7.8 |
| instruction_following | 7.2 | 6.6 | 6.1 |
| summarization | 7.4 | 7.3 | 7.4 |
| reasoning | 4.5 | 5.6 | 6.4 |

Change in score compared with fp16. The flat line is zero (no change); points above it beat fp16:

```mermaid
xychart-beta
    title "int8 vs fp16: score change by category"
    x-axis [coding, factual, maths, instruction, summary, reasoning]
    y-axis "Score change" -2 --> 2
    line [0.2, -0.1, 0.0, -0.6, -0.1, 1.1]
    line [0, 0, 0, 0, 0, 0]
```

```mermaid
xychart-beta
    title "int4 vs fp16: score change by category"
    x-axis [coding, factual, maths, instruction, summary, reasoning]
    y-axis "Score change" -2 --> 2
    line [-0.8, -1.1, -1.0, -1.1, 0.0, 1.9]
    line [0, 0, 0, 0, 0, 0]
```

### Key findings

1. **int8 is a free win.** Half the size and 1.65× faster with no measurable quality loss (7.62 vs 7.53, within noise). 26 of 60 int8 answers are byte-identical to fp16, and most others differ only in wording.
2. **int4 costs about 5% quality for 3.5× compression and 2.1× speed.** Unlike int8, its answers diverge: only 5 of 60 match fp16 exactly, and the losses are real errors rather than phrasing:
   - arithmetic slip: summed 12+18+20+30+40 as 110 (Q35)
   - factual error: claimed each thread has its own memory space (Q1)
   - wrong claim that lists are faster than tuples (Q26)
   - degenerate repetition loop on database indexes (Q4)
   - instruction violation: used the forbidden word "function" (Q54)
3. **int4's reasoning lead is noise, not a trend.** Most of its +1.9 lead over fp16 comes from two questions, Q11 (machines) and Q19 (race position), where fp16 happened to go wrong; the rest is int4 getting slightly further before the 128-token cut-off. Quantization changes which answer a small model lands on; it does not make it reason better. With 10 reasoning questions, those two flips alone move the category average by 1.5 points.
4. **The base model's limits dominate quantization.** All three precisions fail the same trick questions (Q14 "all but 9" sheep, Q17 roses syllogism) and all answer the same way on Q56. Choosing a bigger model would matter more than choosing a precision.
5. **Instruction-following is the weakest skill and degrades with precision** (7.2 → 6.6 → 6.1). Every model ignores exact sentence and word counts ("exactly two sentences" yields one; "≤ 30 words" yields 45+), and int4 drifts furthest past length limits (40 words for "exactly 20").

### Recommendation

Use **int8** as the default: same quality as fp16 at half the memory and 1.65× the speed. Use **int4** only when memory or latency is the hard constraint and occasional factual or arithmetic errors are acceptable, for example on 8 GB devices or for drafts that a human reviews.

### Caveats

- **Truncation:** `max_tokens=128` cut off 99 of 180 answers, and many maths and reasoning answers before the final result. Those were scored 5–8 for correct-but-unfinished work, which depresses absolute scores for every precision. Raise `max_tokens` to 512 for a fairer reasoning test.
- **Small sample:** 10 questions per category means a single answer moves a category mean by up to 1 point. Differences under ~0.5 overall are not meaningful.
- **Single run, single judge:** generation is greedy and was run once; scores come from one grader. Re-scoring with `judge.py` will give different absolute numbers.
- **Q56 is debatable:** the dataset expects YES to "Is Python a compiled language?"; all models said NO and were scored 2.
- **Latency** is wall-clock on one machine, including prompt processing; mean latency is lower than median because short-answer categories finish early.
