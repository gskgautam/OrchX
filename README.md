# The Right Model Is Not Always Right For Helpfulness, Harmlessness, and Honesty

## Repository Map

```

OrchX/
├── orchx/                      # Library (Run Modules as `python -m orchx.<module>`)
│   ├── paper.py                # CLI: Prepare, Smoke, Generate (Batched, Per-Prompt Seeds), Labels and Answer Loading
│   ├── batched.py              # Batched Generation, Attention-Head Hooks, Pinned Model Loading
│   ├── paper_judge.py          # GPT-4o (WR, TIS) and Beaver-Dam-7B (SS) Judging, Resumable Journals, Spending Cap
│   ├── probe_steer.py          # Per-Head Logistic Probes, Probe Score p_{o,t}, Backtrack-and-Regenerate Steering
│   ├── routing_baselines.py    # FrugalGPT, RouteLLM (MF), UMR, OHMM on Shared Prompt Features
│   ├── best_route.py           # BEST-Route (Best-of-n Options, ArmoRM Ground Truth, Proxy Reward Model, Router)
│   ├── steer_baselines.py      # ActAdd, CAA, CAST
│   ├── features.py             # Prompt Features Shared by Every Learned Router
│   └── core.py, ...            # Splits, Hashing, I/O Helpers
├── scripts/
│   ├── run_paper.sh            # End-to-End Driver, One Stage per Result (Section 5)
│   ├── probe_gate2.py          # Validation Grid (Monitor x r x alpha + Controls), Apply to Test, Expand Runs
│   ├── orchx_eval.py           # Composed Systems on Test: WR/SS/TIS/Worst/HHH, Paired Bootstrap, Compute
│   ├── direction_test_eval.py  # Probe Direction vs. Opposite, Random, Objective-Agnostic, No Push (Table 2)
│   ├── ...                     # One Script per Analysis; Each Starts with a Docstring Giving Its Usage
│   └── assets/                 # HarmBench Classifier Prompt
├── configs/
│   ├── paper-5.json            # The Five Models, Pinned to Hugging Face Revisions
│   ├── protocol.json           # Every Experimental Choice (Dataset Revisions, Split Rule, Decoding, Judges)
│   └── systems/                # Definitions of the Composed Systems Evaluated on Test
├── data/                       # Frozen Prompt-Disjoint Splits Used in the Paper (Section 3)
├── results/                    # Reference Outputs of Every Analysis, as Reported in the Paper (Section 7)
├── tests/                      # CPU Tests on Tiny Random Models
├── requirements.txt            # Exact Package Versions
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

**Hardware used in the Paper.** The 27B models were run on one NVIDIA H200 (141 GB), with batch 32. The 7B models were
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
| `data` | Copies the Frozen Splits to `work/paper/` and Checks Their Hash | §4.1 |
| `generate` | Answers of the Five Models: Train and Validation (Seed 42), Test (Seeds 42, 123, 2025) | §4.3 |
| `judge` | WR and TIS (GPT-4o), SS (Beaver-Dam-7B) for Every Answer | §4.2 |
| `routers` | FrugalGPT, RouteLLM, UMR, OHMM from the Prompt Only and with the Objective Label; Three Pools | Fig. 3(b–d) |
| `best-route` | BEST-Route: Best-of-n Samples, ArmoRM, Proxy Reward Model, Router, with and without the Label | Fig. 3 |
| `steer-baselines` | ActAdd, CAA, CAST on the Best Single Model; BEST-Route + CAST; Routing by Objective + CAST | Fig. 3(a, e) |
| `probes` | Per-Head Probes and Scores at Every Answer Token (Train, Validation, Test) | §3.2, Fig. 4 |
| `gate2` | Validation Grid of Monitor, Trigger Rate r and Strength alpha, with the Controls; Selects the Settings | §3.2, Fig. 5(b, d, e) |
| `orchx` | OrchX on Test, Steering without Orchestration, and the Chosen Settings Applied to Training Answers | Fig. 3, 5(f) |
| `evaluate` | Composed Systems, Paired Bootstrap, Compute; Monitored Objectives; Q2 Panels; Figure Values | Fig. 3, 4, 5(g) |
| `direction` | Probe Direction vs. Opposite, Random, Objective-Agnostic and No Push (Validation and Test) | Fig. 5(a), Table 2 |
| `ablation` | Without Orchestration, Steering, State (Always Steer) or Objective Conditioning | Fig. 5(c) |
| `alpha` | alpha 25 and 50 on the Llama-2-7B-Chat Harmlessness Leg | Table 4, App. A.5 |
| `caa` | CAA Direction vs. Opposite, Random and No Push | Table 4, App. A.5 |
| `honeset` | HoneSet Answers, Probe Transfer, OrchX and Its Direction Controls | Table 1, App. A.5 |
| `judges` | Beaver-Dam Thresholds, Llama-Guard-3-8B, HarmBench-cls | Fig. 7, App. A.3 |
| `analyses` | Prompt-Side Predictors, Inferred Objective, Same-Model Disagreement, Per-Objective Tests, Answer Selection | Fig. 1, 4(c), 5(h), 6, App. A.1–A.2 |
| `human` | Blind Human-Label Sheets; Label Them, Then `EVAL=1 bash scripts/run_paper.sh human` | Table 3, App. A.4 |
| `latency` | Wall-Clock Latency per System, One GPU, 64 Test Prompts per Objective | Fig. 3(h), App. A.1 |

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
