"""Run from repository root: python -m examples.speculative_gumbel --help."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import platform
import time

import torch
import transformers
from watermark.speculative_gumbel import Options, SpeculativeGumbel, calibrate
from watermark.speculative_gumbel.core import MODES, check_compatibility, KeyedRandom


class TinyTokenizer:
    bos_token_id, eos_token_id, pad_token_id, unk_token_id = 0, 1, 0, None
    all_special_ids = [0, 1]
    def __len__(self):
        return 19
    def get_vocab(self):
        return {str(i): i for i in range(19)}
    def encode(self, text, **kwargs):
        return [0] + [2 + ord(c) % 17 for c in text]
    def decode(self, ids, **kwargs):
        return ' '.join(map(str, ids))
    def apply_chat_template(self, messages, **kwargs):
        return self.encode('user: ' + messages[0]['content'] + '\nassistant:')


def tiny_models():
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(1729)
    cfg = GPT2Config(vocab_size=19, n_positions=1024, n_embd=16, n_layer=1, n_head=2,
                     bos_token_id=0, eos_token_id=1, pad_token_id=0)
    return GPT2LMHeadModel(cfg).eval(), GPT2LMHeadModel(cfg).eval(), TinyTokenizer(), TinyTokenizer()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target-model', default='Qwen/Qwen2.5-3B-Instruct')
    p.add_argument('--draft-model', default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--target-revision', default='main')
    p.add_argument('--draft-revision', default='main')
    p.add_argument('--device', '--target-device', dest='target_device', default='cuda:0')
    p.add_argument('--draft-device', default=None)
    p.add_argument('--dtype', choices=['float32', 'float16', 'bfloat16'], default='bfloat16')
    p.add_argument('--prompt', default='Explain why the sky is blue.')
    p.add_argument('--prompt-file', help='JSON list of strings, or UTF-8 one prompt per line')
    p.add_argument('--prompt-format', choices=['raw', 'chat'], default='chat')
    p.add_argument('--block-size', type=int, default=4)
    p.add_argument('--max-new-tokens', type=int, default=128)
    p.add_argument('--temperature', type=float, default=1.)
    p.add_argument('--top-p', type=float, default=1.)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--master-key', default='research-key')
    p.add_argument('--keys-file', help='JSON list of distinct watermark master keys')
    p.add_argument('--context-width', type=int, default=4)
    p.add_argument('--mode', choices=MODES, default='speculative_gumbel')
    p.add_argument('--compare', action='store_true')
    p.add_argument('--output', default='results/speculative_gumbel.json')
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--trace', action='store_true', help='Save per-block trace (outside core timing where possible)')
    p.add_argument('--fixed-lengths', type=int, nargs='+', default=[32, 64, 128])
    p.add_argument('--tiny', action='store_true', help='Offline randomly initialized CPU models; no downloads')
    p.add_argument('--calibration', help='Previously fitted calibration JSON; use matched lengths/population')
    p.add_argument('--calibrate-from', help='Independent null result JSON, using only target/speculative rows')
    p.add_argument('--calibration-mode', choices=['target', 'speculative'], default='target')
    p.add_argument('--alpha', type=float, default=.01)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.calibrate_from:
        source = json.loads(Path(args.calibrate_from).read_text())
        rows = [r for r in source['runs'] if r['mode'] == args.calibration_mode]
        if source['configuration']['context_width'] != args.context_width:
            raise ValueError('Calibration context width differs')
        identities = [(r['prompt_index'], r['options']['seed']) for r in rows]
        if len(identities) != len(set(identities)):
            raise ValueError('Repeated null outputs across keys are not independent calibration documents')
        fitted = calibrate([r['detection']['combined_score'] for r in rows
                            if r['detection']['combined_score'] is not None], args.context_width, args.alpha)
        fitted['source_sha256'] = hashlib.sha256(Path(args.calibrate_from).read_bytes()).hexdigest()
        output.write_text(json.dumps(fitted, indent=2) + '\n')
        return
    modes = list(MODES) if args.compare else [args.mode]
    if args.tiny:
        torch.set_num_threads(1)
        target, draft, tokenizer, draft_tokenizer = tiny_models()
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.target_model, revision=args.target_revision)
        target = AutoModelForCausalLM.from_pretrained(args.target_model, revision=args.target_revision,
                    torch_dtype=getattr(torch, args.dtype)).to(args.target_device).eval()
        draft = draft_tokenizer = None
        if any(m.startswith('speculative') for m in modes):
            draft_tokenizer = AutoTokenizer.from_pretrained(args.draft_model, revision=args.draft_revision)
            draft = AutoModelForCausalLM.from_pretrained(args.draft_model, revision=args.draft_revision,
                    torch_dtype=getattr(torch, args.dtype)).to(args.draft_device or args.target_device).eval()
    if draft is not None:
        check_compatibility(target, draft, tokenizer, draft_tokenizer)
    prompts = [args.prompt]
    if args.prompt_file:
        raw = Path(args.prompt_file).read_text()
        prompts = json.loads(raw) if args.prompt_file.endswith('.json') else raw.splitlines()
        if not isinstance(prompts, list) or not prompts or not all(isinstance(x, str) and x for x in prompts):
            raise ValueError('Expected nonempty prompt strings')
    keys = json.loads(Path(args.keys_file).read_text()) if args.keys_file else [args.master_key]
    if not keys or len(set(map(str, keys))) != len(keys):
        raise ValueError('Keys must be distinct')
    calibration = json.loads(Path(args.calibration).read_text()) if args.calibration else None
    options = Options(args.block_size, args.max_new_tokens, args.temperature, args.top_p,
                      args.seed, args.master_key, args.context_width)
    eos = target.generation_config.eos_token_id
    eos = [] if eos is None else eos if isinstance(eos, list) else [eos]
    runner = SpeculativeGumbel(target, draft, options, len(tokenizer), eos)
    runs = []
    for pi, prompt in enumerate(prompts):
        ids = (tokenizer.encode(prompt, add_special_tokens=True) if args.prompt_format == 'raw'
               else tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=True,
                                                   add_generation_prompt=True))
        for mode in modes:
            runner.options = replace(options, max_new_tokens=min(8, args.max_new_tokens))
            for _ in range(args.warmup):
                runner.generate(ids, mode)
            # Null modes are generated only once per seed, not duplicated across keys.
            for key in (keys if mode.endswith('gumbel') else keys[:1]):
                for seed in args.seeds or [args.seed]:
                    runner.options = replace(options, master_key=str(key), seed=seed)
                    result = runner.generate(ids, mode, args.trace)
                    start = time.perf_counter()
                    result['detection'] = runner.detect_token_ids(result['generated_token_ids'], ids, calibration)
                    result['detection_without_prompt'] = runner.detect_token_ids(result['generated_token_ids'])
                    result['fixed_length_detection'] = {
                        str(n): dict(available=n <= len(result['generated_token_ids']),
                                     detection=runner.detect_token_ids(result['generated_token_ids'][:n], ids)
                                     if n <= len(result['generated_token_ids']) else None)
                        for n in args.fixed_lengths}
                    result['detection_seconds'] = time.perf_counter() - start
                    result.update(prompt_index=pi, prompt_text=prompt,
                                  generated_text=tokenizer.decode(result['generated_token_ids'], skip_special_tokens=True),
                                  watermark_key_id=hashlib.sha256(str(key).encode()).hexdigest()[:16],
                                  independence_note='Seed replicates with a fixed watermark key are correlated; do not count as independent keys')
                    runs.append(result)
    metadata = dict(configuration=vars(args), versions=dict(python=platform.python_version(), torch=torch.__version__,
                    transformers=transformers.__version__, cuda=torch.version.cuda),
                    models={name: dict(requested_revision=getattr(args, name + '_revision'),
                            resolved_revision=getattr(model.config, '_commit_hash', None),
                            model_type=model.config.model_type, device=str(model.get_input_embeddings().weight.device),
                            dtype=str(model.dtype)) for name, model in [('target', target), ('draft', draft)] if model is not None},
                    prf_version=KeyedRandom.version, runs=runs,
                    measurement='Generation includes prefill, sampling and cache operations; excludes loading, warmup, detection. CUDA synchronized at boundaries.',
                    distribution='Target vocabulary restricted to tokenizer IDs; temperature then stable descending nucleus, both p and q.',
                    baseline_keys='target_gumbel: B only; speculative_gumbel: A proposals / B correction and bonus; not a watermark-strength-matched speed comparison')
    output.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(f'Wrote {len(runs)} runs to {output}')


if __name__ == '__main__':
    main()
