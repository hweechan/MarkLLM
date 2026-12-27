"""Generate matched C4 benchmark outputs, with atomic per-document checkpoints.

TextSeal uses this repository's port, not the original authors' experiment runner.
No changes to the underlying speculative sampling algorithm are made here.
"""
import argparse
from dataclasses import replace
import hashlib
import math
from pathlib import Path
import platform
import time

import torch
import transformers

from evaluation.benchmark_io import (digest, ensure_manifest, read_json, read_prompts,
                                      record_path, write_json)
from utils.transformers_config import TransformersConfig
from watermark.speculative_gumbel import Options, SpeculativeGumbel
from watermark.speculative_gumbel.core import CachedModel, check_compatibility, synchronize


METHODS = ('target', 'target_gumbel', 'speculative', 'speculative_gumbel', 'textseal')
ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='outputs/benchmark/c4')
    p.add_argument('--output', required=True)
    p.add_argument('--target-model', default='Qwen/Qwen2.5-3B')
    p.add_argument('--draft-model', default='Qwen/Qwen2.5-1.5B')
    p.add_argument('--target-revision', default='main')
    p.add_argument('--draft-revision', default='main')
    p.add_argument('--target-device', default='cuda:0')
    p.add_argument('--draft-device', default=None)
    p.add_argument('--dtype', choices=['bfloat16', 'float16', 'float32'], default='bfloat16')
    p.add_argument('--methods', nargs='+', choices=METHODS,
                   default=['target', 'textseal', 'target_gumbel', 'speculative_gumbel'])
    p.add_argument('--max-new-tokens', type=int, default=256)
    p.add_argument('--score-lengths', nargs='+', type=int, default=[128, 256])
    p.add_argument('--context-width', type=int, default=4)
    p.add_argument('--block-size', type=int, default=4)
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--top-p', type=float, default=0.9)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--master-key', default='benchmark-research-key')
    p.add_argument('--textseal-key-a', type=int, default=42)
    p.add_argument('--textseal-key-b', type=int, default=12387)
    p.add_argument('--textseal-alpha', type=float, default=0.5,
                   help='Probability of key A, following the MarkLLM port convention')
    p.add_argument('--textseal-unweighted', action='store_true',
                   help='Disable target-model entropy weighting in the TextSeal port')
    p.add_argument('--warmup', type=int, default=1)
    args = p.parse_args()
    args.methods = list(dict.fromkeys(['target'] + args.methods))
    args.score_lengths = sorted(set(args.score_lengths))
    if args.max_new_tokens < 1 or args.warmup < 0 or any(
            n < 1 or n > args.max_new_tokens for n in args.score_lengths):
        p.error('Require positive lengths <= max-new-tokens and warmup >= 0')
    return args


@torch.inference_mode()
def generate_textseal(model, processor, prompt_ids, options, vocab_size, eos):
    """Use the existing port's processor on raw next-token logits exactly once."""
    cache = CachedModel(model)
    history, generated = list(prompt_ids), []
    synchronize([model])
    start = time.perf_counter()
    cache.append(history)
    while len(generated) < options.max_new_tokens:
        context = torch.tensor([history], dtype=torch.long, device=cache.device)
        # Both baselines restrict the padded output vocabulary to tokenizer IDs.
        logits = cache.next_logits[:vocab_size].unsqueeze(0).float()
        token = int(processor(context, logits).argmax(-1).item())
        generated.append(token)
        history.append(token)
        if token in eos or len(generated) == options.max_new_tokens:
            break
        cache.append([token])
    synchronize([model])
    seconds = time.perf_counter() - start
    return dict(generated_token_ids=generated, generation_seconds=seconds,
                tokens_per_second=len(generated) / seconds,
                termination_reason='eos' if generated[-1] in eos else 'budget',
                statistics={'target_forward_calls': cache.calls, 'draft_forward_calls': 0})


def build_textseal(args, target, tokenizer):
    from watermark.textseal.textseal import TextSealConfig, TextSealLogitsProcessor, TextSealUtils
    cfg = TextSealConfig(str(ROOT / 'config/TextSeal.json'),
        TransformersConfig(target, tokenizer, device=args.target_device,
                           temperature=args.temperature, top_p=args.top_p),
        ngram=args.context_width, key_a=args.textseal_key_a, key_b=args.textseal_key_b,
        mixing_alpha=args.textseal_alpha, use_entropy_weighting=not args.textseal_unweighted,
        scoring_method='v2')
    return TextSealLogitsProcessor(cfg), TextSealUtils(cfg)


def score_views(result, method, args, runner, textseal, tokenizer, target):
    ids = result['generated_token_ids']
    views = {'full': len(ids), **{str(n): n for n in args.score_lengths}}
    scores, texts, cached = {}, {}, {}
    start = time.perf_counter()
    for label, n in views.items():
        if n > len(ids):
            scores[label], texts[label] = None, None
            continue
        if n not in cached:
            tokens = ids[:n]
            values = {}
            # Detect continuation only in both methods. The prompt is never scored.
            if method != 'textseal':
                detected = runner.detect_token_ids(tokens)
                values['speculative_gumbel'] = detected['combined_score']
                values['single_gumbel'] = detected['score_b']
                values['keyed_tokens_scored'] = detected['num_tokens_scored']
            if textseal is not None and method in ('target', 'textseal'):
                device = target.get_input_embeddings().weight.device
                d = textseal.score_sequence(torch.tensor(tokens, dtype=torch.long, device=device))
                values['textseal'] = -math.log10(d.p_value) if d.token_scores else None
                values['textseal_tokens_scored'] = len(d.token_scores)
            cached[n] = (values, tokenizer.decode(tokens, skip_special_tokens=True))
        scores[label], texts[label] = cached[n]
    synchronize([target])
    result.update(scores=scores, texts=texts, detection_seconds=time.perf_counter() - start)


def main():
    args = parse_args()
    data, output = Path(args.data), Path(args.output)
    prompts = read_prompts(data)
    options = Options(block_size=args.block_size, max_new_tokens=args.max_new_tokens,
                      temperature=args.temperature, top_p=args.top_p, seed=args.seed,
                      master_key=args.master_key, context_width=args.context_width)
    config = vars(args).copy()
    config.pop('output')
    code_files = ['examples/run_watermark_benchmark.py', 'evaluation/benchmark_io.py',
                  'watermark/speculative_gumbel/core.py', 'watermark/speculative_gumbel/prf.py',
                  'watermark/textseal/textseal.py', 'config/TextSeal.json']
    data_manifest = read_json(data / 'manifest.json')
    split_hashes = {s: digest(data / f'{s}.jsonl') for s in ('calibration', 'test')}
    if data_manifest['split_sha256'] != split_hashes:
        raise ValueError('Frozen dataset files changed after preparation')
    identity = dict(configuration=config,
                    dataset=data_manifest,
                    split_sha256=split_hashes,
                    code_sha256={name: digest(ROOT / name) for name in code_files},
                    prompt_ids={s: [r['id'] for r in prompts if r['split'] == s]
                                for s in ('calibration', 'test')})
    ensure_manifest(output / 'manifest.json', identity)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.target_model, revision=args.target_revision)
    target = AutoModelForCausalLM.from_pretrained(args.target_model, revision=args.target_revision,
                torch_dtype=getattr(torch, args.dtype)).to(args.target_device).eval()
    if target.get_output_embeddings().weight.shape[0] < len(tokenizer):
        raise ValueError('Target output vocabulary is smaller than tokenizer vocabulary')
    draft = None
    if any(m.startswith('speculative') for m in args.methods):
        dt = AutoTokenizer.from_pretrained(args.draft_model, revision=args.draft_revision)
        draft = AutoModelForCausalLM.from_pretrained(args.draft_model, revision=args.draft_revision,
                    torch_dtype=getattr(torch, args.dtype)).to(args.draft_device or args.target_device).eval()
        check_compatibility(target, draft, tokenizer, dt)
    runtime = dict(python=platform.python_version(), torch=torch.__version__,
                   transformers=transformers.__version__, cuda=torch.version.cuda,
                   models={name: dict(commit=getattr(model.config, '_commit_hash', None),
                                       dtype=str(model.dtype), device=str(model.get_input_embeddings().weight.device))
                           for name, model in [('target', target), ('draft', draft)] if model is not None})
    ensure_manifest(output / 'runtime.json', runtime)
    eos = target.generation_config.eos_token_id
    eos = [] if eos is None else eos if isinstance(eos, list) else [eos]
    runner = SpeculativeGumbel(target, draft, options, len(tokenizer), eos)
    processor = textseal = None
    if 'textseal' in args.methods:
        processor, textseal = build_textseal(args, target, tokenizer)
    warmed = set()
    for pi, row in enumerate(prompts):
        ids = tokenizer.encode(row['prompt'], add_special_tokens=True)
        if len(ids) < args.context_width:
            raise ValueError(f"Prompt {row['id']} is too short for the shared watermark width")
        for model in (target, draft):
            limit = getattr(model.config, 'max_position_embeddings', None) if model is not None else None
            if limit and len(ids) + args.max_new_tokens > limit:
                raise ValueError(f"Prompt {row['id']} exceeds model context limit; no silent truncation")
        seed = (args.seed + int(row['id'][:12], 16)) % (1 << 31)
        methods = ['target'] if row['split'] == 'calibration' else args.methods
        for method in methods:
            path = record_path(output, row['split'], row['id'], method)
            if path.exists():
                existing = read_json(path)
                if (existing['id'], existing['method'], existing['split']) != (row['id'], method, row['split']):
                    raise ValueError(f'Invalid checkpoint {path}')
                continue
            if method not in warmed:
                warm_options = replace(options, seed=seed, max_new_tokens=min(8, options.max_new_tokens))
                runner.options = warm_options
                for _ in range(args.warmup):
                    transformers.set_seed(seed)
                    if method == 'textseal':
                        generate_textseal(target, processor, ids, warm_options, len(tokenizer), eos)
                    else:
                        runner.generate(ids, method)
                warmed.add(method)
            runner.options = replace(options, seed=seed)
            transformers.set_seed(seed)
            result = (generate_textseal(target, processor, ids, runner.options, len(tokenizer), eos)
                      if method == 'textseal' else runner.generate(ids, method))
            score_views(result, method, args, runner, textseal, tokenizer, target)
            result.update(id=row['id'], split=row['split'], method=method, seed=seed,
                          prompt_token_ids=ids, generated_tokens=len(result['generated_token_ids']),
                          implementation='MarkLLM TextSeal port' if method == 'textseal' else 'SpeculativeGumbel core',
                          detector_context='continuation_only',
                          key_policy='One fixed research key/pair per method, one sample per prompt')
            write_json(path, result)
            print(f"[{pi + 1}/{len(prompts)}] {row['split']} {method}: "
                  f"{result['generated_tokens']} tokens, {result['generation_seconds']:.2f}s", flush=True)
    print(f'Generation complete: {output}', flush=True)


if __name__ == '__main__':
    main()
