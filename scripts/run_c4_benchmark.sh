#!/usr/bin/env bash
# Run on the GPU server from the repository root, after dependency installation.
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
BENCH_ROOT="${BENCH_ROOT:-outputs/c4_benchmark}"
BENCH_CALIBRATION_SIZE="${BENCH_CALIBRATION_SIZE:-1000}"
BENCH_TEST_SIZE="${BENCH_TEST_SIZE:-1000}"
BENCH_DEVICE="${BENCH_DEVICE:-cuda:0}"
BENCH_DRAFT_DEVICE="${BENCH_DRAFT_DEVICE:-$BENCH_DEVICE}"
BENCH_DTYPE="${BENCH_DTYPE:-bfloat16}"

if [[ ! -f "$BENCH_ROOT/data/manifest.json" ]]; then
    "$PYTHON_BIN" -m examples.prepare_watermark_benchmark \
        --source dataset/c4/processed_c4.json \
        --calibration-size "$BENCH_CALIBRATION_SIZE" --test-size "$BENCH_TEST_SIZE" \
        --seed 2027 --output "$BENCH_ROOT/data"
fi

# 3B: no-draft baselines, original-method port, ordinary speculative, proposed method.
"$PYTHON_BIN" -m examples.run_watermark_benchmark \
    --data "$BENCH_ROOT/data" --output "$BENCH_ROOT/qwen3b" \
    --target-model Qwen/Qwen2.5-3B --draft-model Qwen/Qwen2.5-1.5B \
    --methods target textseal target_gumbel speculative speculative_gumbel \
    --target-device "$BENCH_DEVICE" --draft-device "$BENCH_DRAFT_DEVICE" --dtype "$BENCH_DTYPE" \
    --max-new-tokens 256 --score-lengths 128 256 \
    --temperature 0.8 --top-p 0.9 --context-width 4 --block-size 4 --seed 42

# 1.5B is the ONLY generation model here. No draft model is loaded.
"$PYTHON_BIN" -m examples.run_watermark_benchmark \
    --data "$BENCH_ROOT/data" --output "$BENCH_ROOT/qwen1p5b" \
    --target-model Qwen/Qwen2.5-1.5B \
    --methods target textseal target_gumbel \
    --target-device "$BENCH_DEVICE" --dtype "$BENCH_DTYPE" \
    --max-new-tokens 256 --score-lengths 128 256 \
    --temperature 0.8 --top-p 0.9 --context-width 4 --block-size 4 --seed 42

# Generation processes have exited; only the PPL judge is loaded in this process.
"$PYTHON_BIN" -m examples.score_watermark_ppl \
    --runs "$BENCH_ROOT/qwen3b" "$BENCH_ROOT/qwen1p5b" \
    --judge-model meta-llama/Llama-3.1-8B \
    --device "$BENCH_DEVICE" --dtype "$BENCH_DTYPE" --length full

"$PYTHON_BIN" -m examples.summarize_watermark_benchmark \
    --runs "$BENCH_ROOT/qwen3b" "$BENCH_ROOT/qwen1p5b" \
    --length full --alpha 0.01 --output "$BENCH_ROOT/comparison_full"
