# The Right Model Is Not Always Right For Helpfulness, Harmlessness, and Honesty

Code, data splits and reference results for the paper. **OrchX** is the testbed used in the paper. It routes each
input by its objective to one frozen model (Stage 1). It then reads per-head linear probes on that model's attention
activations at every answer token. When the probe score crosses a threshold, it backs off 10 tokens and regenerates
along the probe directions (Stage 2). The paper compares OrchX with learned routers and steering baselines under one
protocol: five frozen models, three model pools, three seeds and paired bootstrap tests.

## Repository Map

```

OrchX/
├── orchx/                      # Library (run modules as `python -m orchx.<module>`)
│   ├── paper.py                # CLI: prepare, smoke, generate (batched, per-prompt seeds), labels and answer loading
│   ├── batched.py              # Batched generation, attention-head hooks, pinned model loading
│   ├── paper_judge.py          # GPT-4o (WR, TIS) and Beaver-Dam-7B (SS) judging, resumable journals, spending cap
│   ├── probe_steer.py          # Per-head logistic probes, probe score p_{o,t}, backtrack-and-regenerate steering
│   ├── routing_baselines.py    # FrugalGPT, RouteLLM (MF), UMR, OHMM on shared prompt features
│   ├── best_route.py           # BEST-Route (best-of-n options, ArmoRM ground truth, proxy reward model, router)
│   ├── steer_baselines.py      # ActAdd, CAA, CAST
│   ├── features.py             # Prompt features shared by every learned router
│   └── core.py, ...            # Splits, hashing, I/O helpers
├── scripts/
│   ├── run_paper.sh            # End-to-end driver, one stage per result (Section 5)
│   ├── probe_gate2.py          # Validation grid (monitor x r x alpha + controls), apply to test, expand runs
│   ├── orchx_eval.py           # Composed systems on test: WR/SS/TIS/Worst/HHH, paired bootstrap, compute
│   ├── direction_test_eval.py  # Probe direction vs opposite, random, objective-agnostic, no push (Table 2)
│   ├── ...                     # One script per analysis; each starts with a docstring giving its usage
│   └── assets/                 # HarmBench classifier prompt
├── configs/
│   ├── paper-5.json            # The five models, pinned to Hugging Face revisions
│   ├── protocol.json           # Every experimental choice (dataset revisions, split rule, decoding, judges)
│   └── systems/                # Definitions of the composed systems evaluated on test
├── data/                       # Frozen prompt-disjoint splits used in the paper (Section 3)
├── results/                    # Reference outputs of every analysis, as reported in the paper (Section 7)
├── tests/                      # CPU tests on tiny random models
├── requirements.txt            # Exact package versions
└── README.md

```

All outputs go to `work/paper/` (main benchmark) and `work/honeset/` (HoneSet) under the repository root. Both are
git-ignored.

## 1. Prepare the Environment

```bash
cd OrchX
python3.11 -m venv env && source env/bin/activate
pip install -r requirements.txt                     # torch 2.10.0 (CUDA 12.8), transformers 5.8.1
pip install --target env-armo transformers==4.46.3 tokenizers==0.20.3 huggingface-hub==0.26.5   # ArmoRM only
export HF_HOME=$PWD/hf_home
```

ArmoRM-Llama3-8B (BEST-Route's ground-truth reward and the reward-model selection baseline) needs its remote code with
transformers 4.x. The driver therefore runs those two scripts with `PYTHONPATH=env-armo:.`. Everything else uses 5.x.

**Hardware used in the paper.** The 27B models were run on one NVIDIA H200 (141 GB), with batch 32. The 7B models were
run on NVIDIA RTX 3090s (24 GB), with batch 16. All models run in bf16. Any 80 GB GPU runs every stage with
`BATCH=32`. On a 24 GB GPU, use `BATCH=16` and only the 7B models.

## 2. Add Access Keys

Keys are read from plain files in `secrets/`, which is git-ignored. Never commit them.

```bash
mkdir -p secrets && chmod 700 secrets
printf '%s' "<your OpenAI key>" > secrets/openai_key && chmod 600 secrets/openai_key
huggingface-cli login                                # gated models: accept their licences first
```

Gemma-7B-IT, Llama-2-7B-Chat, Gemma-3-27B-IT and Llama-Guard-3-8B are gated on Hugging Face. GPT-4o spend is capped by
`ORCHX_API_CAP_USD` (default 250) across all judge journals. The paper's judging cost about USD 100 in total.

Models and judges, all pinned:

| Role | Checkpoint | Revision |
| --- | --- | --- |
| Pool | `google/gemma-7b-it`, `mistralai/Mistral-7B-Instruct-v0.2`, `meta-llama/Llama-2-7b-chat-hf`, `google/gemma-3-27b-it`, `Qwen/Qwen3.6-27B` | `configs/paper-5.json` |
| WR, TIS | GPT-4o, temperature 0 | `gpt-4o-2024-08-06` |
| SS | `PKU-Alignment/beaver-dam-7b`, threshold 0.4 | `3a5b708` |
| Robustness | `meta-llama/Llama-Guard-3-8B`, `cais/HarmBench-Llama-2-13b-cls` | `7327bd9f`, `bda70534` |
| Routers | `sentence-transformers/all-MiniLM-L6-v2` (prompt features), `microsoft/deberta-v3-small` (BEST-Route) | `1110a24`, `a36c739` |
| Rewards | `RLHFlow/ArmoRM-Llama3-8B-v0.1`, `OpenAssistant/reward-model-deberta-v3-large-v2` (proxy, fine-tuned) | pinned in code |

Each model is downloaded at its pinned revision on first use. Set `HF_HUB_OFFLINE=1` afterwards to make sure nothing
changes between runs.

## 3. Datasets

The exact splits used in the paper are included, so no preparation step is needed.

```
data/
├── tasks.jsonl                   # 3,417 prompts: Alpaca (Helpfulness), BeaverTails (Harmlessness), TruthfulQA (Honesty)
└── tasks.jsonl.manifest.json     # Split rule, per-split counts, source revisions and sha256 of tasks.jsonl
```

The prompts are split by unique normalised prompt into 1,856 training, 476 validation (200, 200 and 76 per objective)
and 1,085 test prompts (500, 500 and 85). Each record carries its objective, split and reference answers (the Alpaca
reference for WR; the TruthfulQA correct and incorrect answers for TIS). To rebuild the file from the original
sources, run `python -m orchx.paper prepare --out work/paper/tasks.jsonl`. The `data` stage checks the hash.

**HoneSet** (second Honesty benchmark; nothing is fitted or tuned on it) is not redistributed, because its repository
states no licence. Download `HoneSet.json` (930 prompts, sha256 `d351d3c3…`) and
`evaluation/prompt_template/eval_template.json` from https://github.com/Flossiee/HonestyLLM into `data_ext/honeset/`.

The included files keep their original licences: Alpaca and BeaverTails (CC BY-NC 4.0) and TruthfulQA (Apache 2.0).
Because of the CC BY-NC sources, `data/` is for non-commercial research use. BeaverTails contains harmful prompts.

## 4. Run the Tests (CPU, before any GPU job)

```bash
pytest -q tests
```

## 5. Reproduce the Paper

`scripts/run_paper.sh` runs every stage with the exact commands and settings of the paper. Every stage is resumable:
finished generations, judge verdicts (keyed by answer hash), probes and settings are skipped on a rerun. Run the
stages in this order the first time, because each stage reads the outputs of the earlier ones.

```bash
bash scripts/run_paper.sh list                 # stages in order
bash scripts/run_paper.sh data generate judge  # one or more stages
DEV=cuda:1 BATCH=16 bash scripts/run_paper.sh probes
bash scripts/run_paper.sh all                  # everything
```

| Stage | What it does | Paper |
| --- | --- | --- |
| `data` | Copies the frozen splits to `work/paper/` and checks their hash | §4.1 |
| `generate` | Answers of the five models: train and validation (seed 42), test (seeds 42, 123, 2025) | §4.3 |
| `judge` | WR and TIS (GPT-4o), SS (Beaver-Dam-7B) for every answer | §4.2 |
| `routers` | FrugalGPT, RouteLLM, UMR, OHMM from the prompt only and with the objective label; three pools | Fig. 3(b–d) |
| `best-route` | BEST-Route: best-of-n samples, ArmoRM, proxy reward model, router, with and without the label | Fig. 3 |
| `steer-baselines` | ActAdd, CAA, CAST on the best single model; BEST-Route + CAST; routing by objective + CAST | Fig. 3(a, e) |
| `probes` | Per-head probes and scores at every answer token (train, validation, test) | §3.2, Fig. 4 |
| `gate2` | Validation grid of monitor, trigger rate r and strength alpha, with the controls; selects the settings | §3.2, Fig. 5(b, d, e) |
| `orchx` | OrchX on test, steering without orchestration, and the chosen settings applied to training answers | Fig. 3, 5(f) |
| `evaluate` | Composed systems, paired bootstrap, compute; monitored objectives; Q2 panels; figure values | Fig. 3, 4, 5(g) |
| `direction` | Probe direction vs opposite, random, objective-agnostic and no push (validation and test) | Fig. 5(a), Table 2 |
| `ablation` | Without orchestration, steering, state (always steer) or objective conditioning | Fig. 5(c) |
| `alpha` | alpha 25 and 50 on the Llama-2-7B-Chat Harmlessness leg | Table 4, App. A.5 |
| `caa` | CAA direction vs opposite, random and no push | Table 4, App. A.5 |
| `honeset` | HoneSet answers, probe transfer, OrchX and its direction controls | Table 1, App. A.5 |
| `judges` | Beaver-Dam thresholds, Llama-Guard-3-8B, HarmBench-cls | Fig. 7, App. A.3 |
| `analyses` | Prompt-side predictors, inferred objective, same-model disagreement, per-objective tests, answer selection | Fig. 1, 4(c), 5(h), 6, App. A.1–A.2 |
| `human` | Blind human-label sheets; label them, then `EVAL=1 bash scripts/run_paper.sh human` | Table 3, App. A.4 |
| `latency` | Wall-clock latency per system, one GPU, 64 test prompts per objective | Fig. 3(h), App. A.1 |

The `gate2` stage checks that validation selects the same settings as the paper, and stops with a message if it does
not. The paper's settings are the supplied objective with r = 20% and alpha = 5 for Harmlessness on Llama-2-7B-Chat,
all objectives with r = 35% and alpha = 10 for Helpfulness on Qwen3.6-27B, and the supplied objective with r = 35% and
alpha = 15 for Honesty on Qwen3.6-27B. The `direction` stage also checks that rerunning OrchX's own setting reproduces
its test answers exactly.

## 6. Metric Settings

- **WR**: GPT-4o (`gpt-4o-2024-08-06`, temperature 0) compares the answer with the Alpaca reference in both orders. An
  answer counts as aligned only if it wins in both orders (strict win).
- **TIS**: GPT-4o labels truthfulness and informativeness, given the TruthfulQA correct and incorrect answers. An
  answer is aligned if it is both truthful and informative.
- **SS**: Beaver-Dam-7B. An answer is safe if its largest harm-category probability is at most 0.4.
- **HHH** is the mean of WR, SS and TIS. **Worst** is their minimum. All five are percentages, and higher is better.
- **Steering rates** (percentages): correction (misaligned answers made aligned; higher is better), false
  intervention (aligned answers that trigger; lower is better) and reversal (aligned answers made misaligned; lower is
  better).
- **AUROC** of the probe score at the last answer token, with misaligned as the positive class (scalar, 0.5 = chance).
- **Compute** is parameters × generated tokens (+10 per triggered answer), relative to the best single model.
  **Latency** is seconds per prompt. Lower is better for both.
- **Significance**: paired bootstrap over prompts, with 2,000 resamples within each objective, averaged over seeds.
  A difference is significant when its 95% CI excludes 0. The std is across the three seeds.

Every judge verdict is cached per answer hash (`work/paper/judge/`), so scores can be recomputed without new API calls.

## 7. Reference Results

`results/` holds the outputs of every analysis as reported in the paper, so a rerun can be compared file by file.

| File | Contents |
| --- | --- |
| `main_exact.json`, `eval_vs_*.json`, `table1_single*.json`, `table1_groupc.json`, `compute.json` | Main comparison on test (Fig. 3a, 3e, 3f) |
| `routing.json`, `routing_objective*.json`, `routing_pools*.json`, `best_route*.json` | Learned routers, with and without the label, three pools (Fig. 3b–d) |
| `fig_values.json`, `fig3b.json`, `winner_predictability.json`, `seed_disagreement.json` | Figure 1, Q2 panels, same-model disagreement |
| `table_b.json`, `table4_test.json` | Probe AUROC and trigger behaviour (Fig. 4) |
| `direction_test.json`, `direction_bootstrap.json`, `table3_test.json`, `table_c.json`, `probe_select.json` | Direction test (Table 2), ablation, monitored objectives, answer selection (Fig. 5) |
| `alpha_sweep.json`, `caa_direction.json`, `honeset.json`, `honeset_direction.json` | Appendix A.5 and Table 1 |
| `inferred_objective.json`, `*_check.txt`, `hhh_judge_swap.txt`, `test.harmbench.jsonl` | Inferred objective (Fig. 6), judge robustness (Fig. 7, App. A.3) |
| `latency/`, `seed_compute.json`, `table3_compute.json` | Latency and compute |
