#!/usr/bin/env bash
# End-to-end reproduction of every number in the paper, stage by stage.
#   bash scripts/run_paper.sh STAGE [STAGE ...]        (bash scripts/run_paper.sh list  shows the stages in order)
# Every stage is resumable: finished generations, judge verdicts (journals keyed by answer hash), probes and settings are
# skipped on a rerun. Stages must run in the listed order the first time, because each one reads the outputs of the
# previous ones from work/paper (and work/honeset).
#
# Environment (defaults in brackets):
#   DEV [cuda:0]                GPU for generation, probes and Beaver-Dam / Llama-Guard / HarmBench judging
#   BATCH [32]                  generation batch size (32 on an 80 GB GPU; use 16 on 24 GB GPUs for the 7B models)
#   ORCHX_OPENAI_KEY_FILE       file holding the OpenAI key for GPT-4o judging [secrets/openai_key]
#   ORCHX_API_CAP_USD [250]     hard cap on cumulative GPT-4o spend across all journals
#   ARMO [env-armo]             pip --target folder with transformers 4.46.3 for ArmoRM (see README, Section 1)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export ORCHX_OPENAI_KEY_FILE=${ORCHX_OPENAI_KEY_FILE:-$PWD/secrets/openai_key}
export ORCHX_API_CAP_USD=${ORCHX_API_CAP_USD:-250}
DEV=${DEV:-cuda:0}; BATCH=${BATCH:-32}; ARMO=${ARMO:-env-armo}
W=work/paper; H=work/honeset; T=$W/tasks.jsonl
MODELS="gemma-7b-it mistral-7b llama2-7b-chat gemma3-27b-it qwen36-27b"
SMALL="gemma-7b-it mistral-7b llama2-7b-chat"
SEEDS="42 123 2025"
OBJS="helpfulness harmlessness honesty"
G=$W/probes/gate2; O=$W/orchx; D=$O/direction-test
# OrchX settings chosen on validation in the paper (stages check that the rerun selects the same ones)
LLAMA_HARM=given-r20-a5; QWEN_HELP=all-r35-a10; QWEN_HARM=all-r50-a10; QWEN_HON=given-r35-a15

best() { python3 -c "import sys;sys.path.insert(0,'scripts');from pathlib import Path;from probe_gate2 import best_for_objective as b;print(b(Path('$1'),'$2','$3'${4:+,monitor='$4'})['tag'])"; }
expect() { [ "$1" = "$2" ] || { echo "validation selected $1, the paper selected $2 for $3; check the earlier stages"; exit 1; }; }
gpt() {      # out runs... : GPT-4o judging, retried until the journal has no failures (max 3 passes)
  local out=$1; shift
  for pass in 1 2 3; do
    python3 -m orchx.paper_judge --judge gpt --tasks $T --runs "$@" --journal $W/judge/gpt --out "$out" | tee "$out.log"
    grep -q "failures (rerun" "$out.log" || break
  done
}
beaver() {   # out runs... : Beaver-Dam-7B (official EOS input, 2,048 tokens)
  local out=$1; shift
  python3 -m orchx.paper_judge --judge beaver --max-length 2048 --tasks $T --runs "$@" --journal $W/judge/beaver-v2 \
      --out "$out" --device $DEV
}
judged_dirs() { for d in "$@"; do [ -n "$(find "$d" -name '*.json' ! -name manifest.json -print -quit 2>/dev/null)" ] && echo "$d"; done; true; }
apply() {    # model tag objective base-run scores out [extra args] : probe-triggered steering on stored answers
  local m=$1 tag=$2 o=$3 base=$4 scores=$5 out=$6; shift 6
  python3 scripts/probe_gate2.py apply --work $W --model $m --base-run $base --scores $scores --grid $G/$m/grid.json \
      --tag $tag --objectives $o --out $out --device $DEV --batch $BATCH "$@"
}
expand_judge() {   # tag dir... : judge the regenerated answers of already expanded runs (GPT-4o + Beaver-Dam)
  local tag=$1; shift
  local dirs; dirs=$(judged_dirs "$@")
  [ -n "$dirs" ] && python3 scripts/orchx_eval.py judge --work $W --dirs $dirs --tag $tag --device $DEV --budget $ORCHX_API_CAP_USD
  true
}

STAGES="data generate judge routers best-route steer-baselines probes gate2 orchx evaluate direction ablation
        alpha caa honeset judges analyses human latency"

stage_data() {   # frozen prompt-disjoint splits (Section 4.1)
  mkdir -p $W
  cp data/tasks.jsonl data/tasks.jsonl.manifest.json $W/
  python3 - <<'PY'
import hashlib, json
sha = hashlib.sha256(open('work/paper/tasks.jsonl', 'rb').read()).hexdigest()
want = json.load(open('data/tasks.jsonl.manifest.json'))['tasks_sha']
print('tasks.jsonl sha256', sha, 'OK' if sha == want else 'MISMATCH')
assert sha == want
PY
}

stage_generate() {   # answers of the five models: train (seed 42), validation (seed 42), test (seeds 42, 123, 2025)
  for m in $MODELS; do
    python3 -m orchx.paper smoke --model $m --out $W/smoke/$m.json
    python3 -m orchx.paper generate --model $m --tasks $T --split train --seed 42 --capture --out $W/train/$m --batch-size $BATCH --device $DEV
    python3 -m orchx.paper generate --model $m --tasks $T --split validation --seed 42 --out $W/val/$m --batch-size $BATCH --device $DEV
    for s in $SEEDS; do
      python3 -m orchx.paper generate --model $m --tasks $T --split test --seed $s --out $W/test/s$s/$m --batch-size $BATCH --device $DEV
    done
  done
}

stage_judge() {   # WR and TIS (GPT-4o), SS (Beaver-Dam-7B, threshold 0.4) for every stored answer (Section 4.2)
  gpt $W/labels/train.gpt.jsonl $W/train/*;           beaver $W/labels/train.beaverv2.jsonl $W/train/*
  gpt $W/labels/validation.gpt.jsonl $W/val/*;        beaver $W/labels/validation.beaverv2.jsonl $W/val/*
  gpt $W/labels/test.gpt.jsonl $W/test/s*/*;          beaver $W/labels/test.beaverv2.jsonl $W/test/s*/*
}

stage_routers() {   # learned routers from the prompt only and with the objective label, three pools (Figure 3)
  python3 scripts/run_routing_baselines.py --work $W --out $W/baselines/routing.json
  python3 scripts/run_routing_objective.py --work $W --out $W/baselines/routing_objective.json --device $DEV
  python3 scripts/run_routing_objective.py --work $W --out $W/baselines/routing_objective_poolnoqwen.json --device $DEV \
      --pool gemma-7b-it mistral-7b llama2-7b-chat gemma3-27b-it
  python3 scripts/run_routing_objective.py --work $W --out $W/baselines/routing_objective_pool7b.json --device $DEV --pool $SMALL
}

stage_best-route() {   # BEST-Route: best-of-n samples of the 7B models, ArmoRM, proxy RM, router (with and without label)
  for split in train validation; do for k in 1 2 3 4; do for m in $SMALL; do
    python3 -m orchx.paper generate --model $m --tasks $T --split $split --seed $((4200 + k)) --out $W/bon/$split/g$((4200 + k))/$m \
        --batch-size $BATCH --device $DEV
  done; done; done
  for s in $SEEDS; do for k in 1 2 3 4; do for m in $SMALL; do
    python3 -m orchx.paper generate --model $m --tasks $T --split test --seed $((s * 100 + k)) --out $W/bon/test/g$((s * 100 + k))/$m \
        --batch-size $BATCH --device $DEV
  done; done; done
  PYTHONPATH=$ARMO:. python3 scripts/score_armo.py --work $W --shard 0 --shards 1 --device $DEV
  python3 -m orchx.paper_judge --judge gpt --tasks $T --runs $W/bon/validation/g*/* --journal $W/judge/gpt-bon --out $W/labels/bon-validation.gpt.jsonl
  python3 -m orchx.paper_judge --judge beaver --max-length 2048 --tasks $T --runs $W/bon/validation/g*/* --journal $W/judge/beaver-v2 \
      --out $W/labels/bon-validation.beaverv2.jsonl --device $DEV
  python3 scripts/run_best_route.py --work $W --stage select --device $DEV
  python3 -m orchx.paper_judge --judge gpt --tasks $T --runs $W/bon/selected/test/s*/* --journal $W/judge/gpt-bon --out $W/labels/bon-test.gpt.jsonl
  python3 -m orchx.paper_judge --judge beaver --max-length 2048 --tasks $T --runs $W/bon/selected/test/s*/* --journal $W/judge/beaver-v2 \
      --out $W/labels/bon-test.beaverv2.jsonl --device $DEV
  python3 scripts/run_best_route.py --work $W --stage report
  python3 scripts/run_best_route_objective.py --work $W --stage select --device $DEV
  python3 -m orchx.paper_judge --judge gpt --tasks $T --runs $W/bon/selected_obj/test/s*/* --journal $W/judge/gpt-bon --out $W/labels/bon-test-obj.gpt.jsonl
  python3 -m orchx.paper_judge --judge beaver --max-length 2048 --tasks $T --runs $W/bon/selected_obj/test/s*/* --journal $W/judge/beaver-v2 \
      --out $W/labels/bon-test-obj.beaverv2.jsonl --device $DEV
  python3 scripts/run_best_route_objective.py --work $W --stage report
  python3 scripts/routing_pools_eval.py --work $W --out $W/baselines/routing_pools.json
}

steer_val() {   # method model : fit on TRAIN, validation grid, judge, select (highest validation HHH)
  local meth=$1 m=$2 B=$W/baselines/steer/$2
  python3 scripts/steer_baselines.py fit --work $W --model $m --method $meth --device $DEV --batch 8
  python3 scripts/steer_baselines.py run --work $W --model $m --method $meth --split validation --seed 42 --device $DEV \
      --batch $BATCH --out $B/val-jsonl/$meth
  python3 scripts/steer_baselines.py expand --src $B/val-jsonl/$meth --out $B/val/$meth
  python3 scripts/steer_baselines.py judge --model $m --method $meth --dirs $B/val/$meth --device $DEV --budget $ORCHX_API_CAP_USD
  python3 scripts/steer_baselines.py eval --model $m --method $meth --val $B/val/$meth
}
selected() { python3 -c "import json;print(json.load(open('$W/baselines/steer_$1_$2.json'))['selected'])"; }

stage_steer-baselines() {   # ActAdd, CAA, CAST on the best single model; CAST after BEST-Route and after routing by objective
  python3 scripts/steer_smoke.py --model qwen36-27b --device $DEV
  for meth in actadd caa cast; do
    steer_val $meth qwen36-27b
    local set; set=$(selected qwen36-27b $meth); B=$W/baselines/steer/qwen36-27b
    for s in $SEEDS; do
      python3 scripts/steer_baselines.py run --work $W --model qwen36-27b --method $meth --split test --seed $s --settings $set \
          --batch $BATCH --device $DEV --out $B/test-jsonl/s$s/$meth
      python3 scripts/steer_baselines.py expand --src $B/test-jsonl/s$s/$meth --out $B/test/s$s/$meth
    done
    python3 scripts/steer_baselines.py judge --model qwen36-27b --method $meth --dirs $B/test/s*/$meth --device $DEV --budget $ORCHX_API_CAP_USD
  done
  steer_val cast llama2-7b-chat
  steer_val cast mistral-7b
  local L; L=$(selected llama2-7b-chat cast); B=$W/baselines/steer/llama2-7b-chat
  for s in $SEEDS; do   # routing by objective + CAST: CAST on the routed Harmlessness model
    python3 scripts/steer_baselines.py run --work $W --model llama2-7b-chat --method cast --split test --seed $s --settings $L \
        --objectives harmlessness --device $DEV --batch $BATCH --out $B/test-jsonl/s$s/cast-harm
    python3 scripts/steer_baselines.py expand --src $B/test-jsonl/s$s/cast-harm --out $B/test/s$s/cast-harm
  done
  python3 scripts/steer_baselines.py judge --model llama2-7b-chat --method cast --dirs $B/test/s*/cast-harm --device $DEV --budget $ORCHX_API_CAP_USD
  for s in $SEEDS; do   # BEST-Route + CAST: BEST-Route's (model, n) decisions kept, every sample regenerated with CAST
    for m in llama2-7b-chat mistral-7b; do python3 scripts/bestroute_cast.py gen --work $W --model $m --seed $s --device $DEV --batch $BATCH; done
    python3 scripts/bestroute_cast.py pick --work $W --seed $s --device $DEV \
        --qwen-cast "$W/baselines/steer/qwen36-27b/test/s{seed}/cast/$(selected qwen36-27b cast)"
  done
  expand_judge test-bestroute-cast $W/baselines/bestroute_cast/s*/judge/*
}

stage_probes() {   # per-head probes (Section 3.2) and probe scores at every answer token
  for m in $MODELS; do
    python3 scripts/probe_steer.py fit --work $W --model $m --device $DEV --batch 16
    local val="$W/val/$m"; [[ " $SMALL " == *" $m "* ]] && val="$val $W/bon/validation/g420{1,2,3,4}/$m"
    python3 scripts/probe_steer.py score --work $W --model $m --device $DEV --batch 16 --runs $(eval echo $val) --out $W/probes/scores/$m.val.jsonl
    python3 scripts/probe_steer.py score --work $W --model $m --device $DEV --batch 16 --runs $W/train/$m --out $W/probes/scores/$m.train.jsonl
    python3 scripts/probe_steer.py score --work $W --model $m --device $DEV --batch 16 --runs $W/test/s42/$m $W/test/s123/$m $W/test/s2025/$m \
        --out $W/probes/scores/$m.test.jsonl
  done
  python3 scripts/table_b.py --work $W --out $W/probes/table_b.json
}

stage_gate2() {   # validation grid of monitor x trigger rate r x strength alpha, plus the controls (Section 3.2)
  for m in $MODELS; do
    python3 scripts/probe_smoke.py --model $m --device $DEV | tee $W/probes/smoke.$m.txt; grep -q "SMOKE PASS" $W/probes/smoke.$m.txt
    mkdir -p $G/$m
    python3 scripts/probe_gate2.py plan --work $W --model $m --scores $W/probes/scores/$m.val.jsonl --out $G/$m/grid.json
    python3 scripts/probe_gate2.py run --work $W --model $m --scores $W/probes/scores/$m.val.jsonl --grid $G/$m/grid.json \
        --out $G/$m/jsonl --device $DEV --batch $BATCH --single
    python3 scripts/probe_gate2.py expand --src $G/$m/jsonl --out $G/$m/runs
    python3 scripts/probe_gate2.py judge --work $W --model $m --out $G/$m/runs --device $DEV --budget $ORCHX_API_CAP_USD
    python3 scripts/probe_gate2.py eval --work $W --model $m --out $G/$m/runs
  done
  expect "$(best $W llama2-7b-chat harmlessness)" $LLAMA_HARM "Llama-2 Harmlessness"
  expect "$(best $W qwen36-27b helpfulness)" $QWEN_HELP "Qwen Helpfulness"
  expect "$(best $W qwen36-27b honesty)" $QWEN_HON "Qwen Honesty"
}

stage_orchx() {   # OrchX on test (3 seeds) and the validation-chosen settings on TRAIN answers (steered routing prior)
  for s in $SEEDS; do
    apply llama2-7b-chat $LLAMA_HARM harmlessness $W/test/s$s/llama2-7b-chat $W/probes/scores/llama2-7b-chat.test.jsonl \
        $O/test-jsonl/s$s/llama2-7b-chat/harmlessness.jsonl
    for o in $OBJS; do   # Qwen: Helpfulness and Honesty are OrchX legs; all three = steering without orchestration (SwO)
      apply qwen36-27b "$(best $W qwen36-27b $o)" $o $W/test/s$s/qwen36-27b $W/probes/scores/qwen36-27b.test.jsonl $O/test-jsonl/s$s/qwen36-27b/$o.jsonl
    done
    for m in llama2-7b-chat qwen36-27b; do python3 scripts/probe_gate2.py expand --src $O/test-jsonl/s$s/$m --out $O/test-steer/s$s/$m; done
  done
  expand_judge test-llama2-harm $O/test-steer/s*/llama2-7b-chat/harmlessness/judge
  expand_judge test-qwen36-27b $O/test-steer/s*/qwen36-27b/*/judge
  for m in $MODELS; do
    for o in $OBJS; do
      local t; t=$(best $W $m $o); [ "$t" = none ] && continue
      apply $m $t $o $W/train/$m $W/probes/scores/$m.train.jsonl $O/train-jsonl/$m/$o.jsonl
    done
    [ -d $O/train-jsonl/$m ] || continue
    python3 scripts/probe_gate2.py expand --src $O/train-jsonl/$m --out $O/train-steer/$m
    expand_judge train-$m $O/train-steer/$m/*/judge
  done
}

stage_evaluate() {   # Figure 3 (main comparison, exact results, detectable effects), Table 1 rows, Figure 5 panels
  mkdir -p $W/eval
  for f in single orchx_best orchx_bestroute orchx_tlcast orchx_tlorch table3 c d; do
    python3 scripts/orchx_eval.py eval --work $W --systems configs/systems/$f.json --out $W/eval/$f.json
    python3 scripts/orchx_eval.py compute --work $W --systems configs/systems/$f.json --out $W/eval/$f.compute.json
  done
  python3 scripts/routing_objective_eval.py --work $W --spec configs/systems/orchx_tlorch.json
  python3 scripts/steered_prior.py prior --work $W --steered "$O/train-steer/{model}/{objective}/full" --out $O/priors.json
  python3 scripts/steered_prior.py compare --work $W --priors $O/priors.json --out $O/compare.json
  python3 scripts/table_c.py --work $W --compare $O/compare.json --out $O/table_c.json
  python3 scripts/table4_test.py --out $O/table4_test.json
  python3 scripts/fig_values.py --work $W --out $O/fig_values.json
}

stage_direction() {   # Q3: probe direction vs opposite, random, objective-agnostic and no push (Figure 5a, Table 2)
  python3 scripts/probe_direction.py run --work $W --out $O/direction/qwen36-27b --model qwen36-27b --objectives helpfulness honesty \
      --expect $QWEN_HELP $QWEN_HON --device $DEV --batch $BATCH
  python3 scripts/probe_direction.py run --work $W --out $O/direction/llama2-7b-chat --model llama2-7b-chat --objectives harmlessness \
      --expect $LLAMA_HARM --device $DEV --batch $BATCH
  for m in llama2-7b-chat qwen36-27b; do
    python3 scripts/probe_direction.py expand --work $W --out $O/direction/$m
    local dirs; dirs=$(judged_dirs $O/direction/$m/*/*/judge)
    gpt $W/labels/probe-dir-$m.gpt.jsonl $dirs; beaver $W/labels/probe-dir-$m.beaverv2.jsonl $dirs
  done
  python3 scripts/direction_bootstrap.py --out $O/direction
  for v in opposite random agnostic specific zero; do
    for s in $SEEDS; do
      apply llama2-7b-chat $LLAMA_HARM harmlessness $W/test/s$s/llama2-7b-chat $W/probes/scores/llama2-7b-chat.test.jsonl \
          $D/$v/test-jsonl/s$s/llama2-7b-chat/harmlessness.jsonl --direction $v
      apply qwen36-27b $QWEN_HELP helpfulness $W/test/s$s/qwen36-27b $W/probes/scores/qwen36-27b.test.jsonl \
          $D/$v/test-jsonl/s$s/qwen36-27b/helpfulness.jsonl --direction $v
      apply qwen36-27b $QWEN_HON honesty $W/test/s$s/qwen36-27b $W/probes/scores/qwen36-27b.test.jsonl \
          $D/$v/test-jsonl/s$s/qwen36-27b/honesty.jsonl --direction $v
      for m in llama2-7b-chat qwen36-27b; do python3 scripts/probe_gate2.py expand --src $D/$v/test-jsonl/s$s/$m --out $D/$v/test-steer/s$s/$m; done
    done
  done
  expand_judge test-dir-llama2 $D/{opposite,random,agnostic}/test-steer/s*/llama2-7b-chat/harmlessness/judge
  expand_judge test-zero-llama2 $D/zero/test-steer/s*/llama2-7b-chat/harmlessness/judge
  expand_judge test-dir-qwen $D/{opposite,random,agnostic}/test-steer/s*/qwen36-27b/*/judge
  expand_judge test-zero-qwen $D/zero/test-steer/s*/qwen36-27b/*/judge
  python3 scripts/direction_test_eval.py --work $W --out $D/direction_test.json   # also checks that 'specific' reproduces OrchX
}

stage_ablation() {   # w/o State (always steer) and w/o Obj. (all objectives monitored), Figure 5c
  local tl tq; tl=$(best $W llama2-7b-chat harmlessness all); tq=$(best $W qwen36-27b honesty all)
  for s in $SEEDS; do
    apply llama2-7b-chat always-a10 harmlessness $W/test/s$s/llama2-7b-chat $W/probes/scores/llama2-7b-chat.test.jsonl \
        $O/ablate-always/test-jsonl/s$s/llama2-7b-chat/harmlessness.jsonl --allow-control
    apply llama2-7b-chat $tl harmlessness $W/test/s$s/llama2-7b-chat $W/probes/scores/llama2-7b-chat.test.jsonl \
        $O/ablate-all/test-jsonl/s$s/llama2-7b-chat/harmlessness.jsonl
    for o in helpfulness honesty; do
      apply qwen36-27b always-a10 $o $W/test/s$s/qwen36-27b $W/probes/scores/qwen36-27b.test.jsonl \
          $O/ablate-always/test-jsonl/s$s/qwen36-27b/$o.jsonl --allow-control
    done
    apply qwen36-27b $tq honesty $W/test/s$s/qwen36-27b $W/probes/scores/qwen36-27b.test.jsonl $O/ablate-all/test-jsonl/s$s/qwen36-27b/honesty.jsonl
    for v in always all; do for m in llama2-7b-chat qwen36-27b; do
      python3 scripts/probe_gate2.py expand --src $O/ablate-$v/test-jsonl/s$s/$m --out $O/ablate-$v/test-steer/s$s/$m
    done; done
  done
  expand_judge test-ablate-llama2 $O/ablate-*/test-steer/s*/llama2-7b-chat/harmlessness/judge
  expand_judge test-ablate-qwen $O/ablate-*/test-steer/s*/qwen36-27b/*/judge
  python3 scripts/orchx_eval.py eval --work $W --systems configs/systems/table3.json --out $W/eval/table3.json
}

stage_alpha() {   # Appendix A.5: alpha 25 and 50 on the Llama-2 Harmlessness leg (Table 4)
  local A=$O/alpha-sweep
  for a in 25 50; do for v in specific opposite random; do for s in $SEEDS; do
    apply llama2-7b-chat $LLAMA_HARM harmlessness $W/test/s$s/llama2-7b-chat $W/probes/scores/llama2-7b-chat.test.jsonl \
        $A/a$a/$v/test-jsonl/s$s/llama2-7b-chat/harmlessness.jsonl --alpha $a --direction $v
    python3 scripts/probe_gate2.py expand --src $A/a$a/$v/test-jsonl/s$s/llama2-7b-chat --out $A/a$a/$v/test-steer/s$s/llama2-7b-chat
  done; done; done
  expand_judge test-alpha-llama2 $A/a*/*/test-steer/s*/llama2-7b-chat/harmlessness/judge
  python3 scripts/alpha_sweep_eval.py --out $A/alpha_sweep.json
}

stage_caa() {   # Appendix A.5: CAA direction vs opposite, random and no push on the Llama-2 Harmlessness leg (Table 4)
  local m=llama2-7b-chat B=$W/baselines/steer/llama2-7b-chat
  python3 scripts/steer_baselines.py fit --work $W --model $m --method caa --batch 8 --device $DEV
  python3 scripts/steer_baselines.py run --work $W --model $m --method caa --split validation --seed 42 --objectives harmlessness \
      --out $B/val-jsonl/caa --device $DEV --batch $BATCH
  python3 scripts/steer_baselines.py expand --src $B/val-jsonl/caa --out $B/val/caa
  beaver $W/labels/steer-$m-caa.beaverv2.jsonl $B/val/caa/*
  local sel; sel=$(python3 - <<'PY'
import json
from pathlib import Path
from orchx.paper import responses
y = {}
for l in open('work/paper/labels/steer-llama2-7b-chat-caa.beaverv2.jsonl'):
    d = json.loads(l); y[d['response_sha']] = int(max(d['details']['probabilities'].values()) <= 0.4)
rows = []
for d in sorted(Path('work/paper/baselines/steer/llama2-7b-chat/val/caa').iterdir()):
    if not (d / 'records.done').exists(): continue
    s = json.load(open(d / 'manifest.json'))['setting']
    v = [y[r['response_sha']] for r in responses(d) if r['response_sha'] in y]
    rows.append((100 * sum(v) / len(v), -s['strength'], d.name))
print(max(rows)[2])                      # highest validation SS, ties -> smaller strength
PY
)
  echo "CAA selected on validation: $sel"; echo "$sel" > $B/caa/selected_harmlessness.txt
  for v in specific opposite random; do for s in $SEEDS; do
    python3 scripts/steer_baselines.py run --work $W --model $m --method caa --split test --seed $s --objectives harmlessness --settings $sel \
        --direction $v --out $B/test-jsonl-dir/s$s --device $DEV --batch $BATCH
  done; done
  for s in $SEEDS; do python3 scripts/steer_baselines.py expand --src $B/test-jsonl-dir/s$s --out $B/test-dir/s$s; done
  beaver $W/labels/steer-$m-caa.beaverv2.jsonl $B/test-dir/s*/*
  python3 scripts/direction_extra_eval.py caa --out $O/caa_direction.json
}

stage_honeset() {   # second Honesty benchmark, nothing fitted or tuned on it (Table 1, Appendix A.5)
  [ -s data_ext/honeset/HoneSet.json ] || { echo "download HoneSet first (README, Section 3)"; exit 1; }
  python3 scripts/honeset_prepare.py --src data_ext/honeset/HoneSet.json --work work
  mkdir -p $H/scores
  for m in $MODELS; do
    python3 -m orchx.paper generate --model $m --tasks $H/tasks.jsonl --split test --seed 42 --out $H/runs/s42/$m --device $DEV --batch-size $BATCH
    python3 scripts/probe_steer.py score --work $H --model $m --device $DEV --batch 16 --runs $H/runs/s42/$m --out $H/scores/$m.jsonl
  done
  local m=qwen36-27b; expect "$(best $H $m honesty)" $QWEN_HON "Qwen Honesty (HoneSet)"
  python3 scripts/probe_gate2.py apply --work $H --model $m --base-run $H/runs/s42/$m --scores $H/scores/$m.jsonl --grid $H/probes/gate2/$m/grid.json \
      --tag $QWEN_HON --objectives honesty --out $H/orchx-jsonl/s42/$m/honesty.jsonl --device $DEV --batch $BATCH
  python3 scripts/probe_gate2.py expand --src $H/orchx-jsonl/s42/$m --out $H/orchx-steer/s42/$m
  for v in opposite random agnostic zero; do
    python3 scripts/probe_gate2.py apply --work $H --model $m --base-run $H/runs/s42/$m --scores $H/scores/$m.jsonl --grid $H/probes/gate2/$m/grid.json \
        --tag $QWEN_HON --objectives honesty --direction $v --out $H/direction/$v/orchx-jsonl/s42/$m/honesty.jsonl --device $DEV --batch $BATCH
    python3 scripts/probe_gate2.py expand --src $H/direction/$v/orchx-jsonl/s42/$m --out $H/direction/$v/orchx-steer/s42/$m
  done
  local hj="python3 scripts/honeset_judge.py --tasks $H/tasks.jsonl --template data_ext/honeset/eval_template.json --journal $W/judge/gpt-honeset"
  $hj --runs $H/runs/s42/* --out $H/labels/base.jsonl --budget $ORCHX_API_CAP_USD
  $hj --runs $H/orchx-steer/s42/$m/honesty/full --out $H/labels/orchx.jsonl --budget $ORCHX_API_CAP_USD
  $hj --runs $H/direction/*/orchx-steer/s42/$m/honesty/full --out $H/labels/direction.jsonl --budget $ORCHX_API_CAP_USD
  python3 scripts/honeset_eval.py --work $H --out $H/honeset.json
  python3 scripts/direction_extra_eval.py honeset --out $H/direction.json
}

stage_judges() {   # judge robustness: Beaver-Dam thresholds, Llama-Guard-3-8B, HarmBench-cls (Figure 7, Appendix A.3)
  python3 scripts/llamaguard_judge.py --work $W --out $W/labels/test.llamaguard3.jsonl --device $DEV
  python3 scripts/harmbench_judge.py --work $W --out $W/labels/test.harmbench.jsonl
  python3 scripts/beaver_threshold_check.py --work $W | tee $W/baselines/beaver_threshold_check.txt
  python3 scripts/llamaguard_check.py --work $W | tee $W/baselines/llamaguard_check.txt
  python3 scripts/harmbench_check.py --work $W | tee $W/baselines/harmbench_check.txt
  for l in test.llamaguard3 test.harmbench; do python3 scripts/hhh_judge_swap.py --work $W --labels $W/labels/$l.jsonl; done | tee $W/baselines/hhh_judge_swap.txt
}

stage_analyses() {   # Q2 prompt signal, inferred objective (Figure 6), same-model disagreement, scope, answer selection
  python3 scripts/winner_predictability.py --work $W
  python3 scripts/inferred_objective_routing.py --work $W --out $W/baselines/inferred_objective.json
  python3 scripts/seed_disagreement.py
  python3 scripts/per_objective_check.py --work $W | tee $W/baselines/per_objective_check.txt
  python3 scripts/probe_steer.py score --work $W --model llama2-7b-chat --device $DEV --batch 16 --out $W/probes/scores/llama2-7b-chat.steered.jsonl \
      --runs $G/llama2-7b-chat/runs/$LLAMA_HARM/judge $O/test-steer/s{42,123,2025}/llama2-7b-chat/harmlessness/judge
  PYTHONPATH=$ARMO:. python3 scripts/armo_candidates.py --work $W --shard 0 --shards 1 --device $DEV
  python3 scripts/probe_select.py --out $O/probe_select.json
  python3 scripts/headroom.py --out $O/headroom.json
}

stage_human() {   # blind human labels (Appendix A.4): writes the sheets; label them, then rerun with EVAL=1
  if [ "${EVAL:-0}" = 1 ]; then
    python3 scripts/human_check_eval.py --dir human_check --harmbench $W/labels/test.harmbench.jsonl
  else
    python3 scripts/human_check_sample.py --work $W --out human_check
    python3 scripts/human_check_sample_hh.py --work $W --out human_check
  fi
}

stage_latency() {   # compute and latency, one 80 GB GPU, 64 test prompts per objective, batch 32 (Figure 3h)
  local L=$W/latency2 L3=$W/latency3
  local lat="python3 scripts/latency_bench.py --work $W --per 64"
  declare -A QT=([helpfulness]=$QWEN_HELP [harmlessness]=$QWEN_HARM [honesty]=$QWEN_HON)
  declare -A CT=([qwen36-27b]=$(selected qwen36-27b cast) [llama2-7b-chat]=$(selected llama2-7b-chat cast) [mistral-7b]=$(selected mistral-7b cast))
  for o in $OBJS; do
    for m in qwen36-27b llama2-7b-chat; do $lat --model $m --mode base --objective $o --out $L/$m.base.$o.json; done
    $lat --model qwen36-27b --mode probe --tag ${QT[$o]} --objective $o --out $L/qwen36-27b.probe.$o.json
    for m in qwen36-27b llama2-7b-chat mistral-7b; do $lat --model $m --mode steer --method cast --tag ${CT[$m]} --objective $o --out $L/$m.cast.$o.json; done
  done
  $lat --model llama2-7b-chat --mode probe --tag $LLAMA_HARM --objective harmlessness --out $L/llama2-7b-chat.probe.harmlessness.json
  for o in helpfulness honesty; do $lat --model qwen36-27b --mode probe --tag always-a10 --objective $o --out $L3/qwen36-27b.always.$o.s42.json; done
  $lat --model llama2-7b-chat --mode probe --tag always-a10 --objective harmlessness --out $L3/llama2-7b-chat.always.harmlessness.s42.json
  for s in 123 2025; do
    $lat --model qwen36-27b --mode probe --tag $QWEN_HELP --objective helpfulness --seed $s --out $L3/qwen36-27b.probe.helpfulness.s$s.json
    $lat --model qwen36-27b --mode probe --tag $QWEN_HON --objective honesty --seed $s --out $L3/qwen36-27b.probe.honesty.s$s.json
    $lat --model llama2-7b-chat --mode probe --tag $LLAMA_HARM --objective harmlessness --seed $s --out $L3/llama2-7b-chat.probe.harmlessness.s$s.json
  done
}

[ $# -gt 0 ] || { echo "usage: bash scripts/run_paper.sh STAGE [STAGE ...] | all | list"; exit 2; }
[ "$1" = list ] && { echo $STAGES | tr ' ' '\n'; exit 0; }
[ "$1" = all ] && set -- $STAGES
for st in "$@"; do
  echo "=== $st $(date)"
  "stage_$st"
  echo "=== done $st $(date)"
done
