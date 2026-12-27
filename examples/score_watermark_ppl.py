"""Score saved benchmark continuations using a separate Llama judge process."""
import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers

from evaluation.benchmark_io import (complete_records, digest, ensure_manifest, read_json,
                                      record_path, write_json)


@torch.inference_mode()
def continuation_nll(text, model, tokenizer, window, stride):
    """One BOS; score every continuation token once with bounded sliding context."""
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if not tokens:
        return dict(status='empty_text', nll_sum=0., scored_tokens=0, ppl=None)
    if tokenizer.bos_token_id is None:
        raise ValueError('This PPL protocol requires a tokenizer with a BOS token')
    ids = [tokenizer.bos_token_id] + tokens
    device = model.get_input_embeddings().weight.device
    next_position, nll_sum, count = 1, 0., 0
    while next_position < len(ids):
        end = min(len(ids), next_position + stride)
        begin = max(0, end - window)
        x = torch.tensor([ids[begin:end]], dtype=torch.long, device=device)
        logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0]
        offset = next_position - begin - 1
        labels = x[0, offset + 1:]
        loss = F.cross_entropy(logits[offset:-1].float(), labels, reduction='sum')
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite judge loss; no silent replacement')
        nll_sum += float(loss)
        count += labels.numel()
        next_position = end
    mean = nll_sum / count
    return dict(status='ok' if mean < 709 else 'ppl_overflow', nll_sum=nll_sum,
                scored_tokens=count, ppl=math.exp(mean) if mean < 709 else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+', required=True, help='Completed generation directories')
    p.add_argument('--judge-model', default='meta-llama/Llama-3.1-8B')
    p.add_argument('--judge-revision', default='main')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--dtype', choices=['bfloat16', 'float16', 'float32'], default='bfloat16')
    p.add_argument('--length', default='full', help='full, or a saved generation-token prefix length')
    p.add_argument('--window', type=int, default=1024)
    p.add_argument('--stride', type=int, default=512)
    args = p.parse_args()
    if not 1 <= args.stride < args.window:
        p.error('Require 1 <= stride < window')
    loaded = [(Path(path), *complete_records(path)) for path in args.runs]
    for _, manifest, _ in loaded:
        if args.length not in ['full'] + list(map(str, manifest['configuration']['score_lengths'])):
            p.error(f'Length {args.length} was not saved during generation')
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.judge_model, revision=args.judge_revision)
    model = AutoModelForCausalLM.from_pretrained(args.judge_model, revision=args.judge_revision,
                torch_dtype=getattr(torch, args.dtype)).to(args.device).eval()
    limit = getattr(model.config, 'max_position_embeddings', None)
    if limit and args.window > limit:
        p.error('PPL window exceeds judge context limit')
    settings = dict(model=args.judge_model, requested_revision=args.judge_revision,
                    resolved_revision=getattr(model.config, '_commit_hash', None),
                    dtype=args.dtype, window=args.window, stride=args.stride, length=args.length,
                    protocol='continuation-only, special tokens stripped before retokenizing; one BOS; all text tokens scored once',
                    torch=torch.__version__, transformers=transformers.__version__,
                    script_sha256=digest(__file__))
    for directory, manifest, records in loaded:
        destination = directory / f'quality_{args.length}'
        ensure_manifest(destination / 'manifest.json', dict(
            judge=settings, generation_manifest_sha256=digest(directory / 'manifest.json')))
        rows = [row for row in records if row['split'] == 'test']
        for i, row in enumerate(rows):
            path = destination / f"{row['id']}.{row['method']}.json"
            source_sha = digest(record_path(directory, 'test', row['id'], row['method']))
            if path.exists():
                if read_json(path)['generation_sha256'] != source_sha:
                    raise ValueError(f'Stale PPL checkpoint: {path}')
                continue
            text = row['texts'][args.length]
            result = (dict(status='output_too_short', nll_sum=0., scored_tokens=0, ppl=None)
                      if text is None else continuation_nll(text, model, tokenizer, args.window, args.stride))
            result.update(id=row['id'], method=row['method'], generation_sha256=source_sha)
            write_json(path, result)
            print(f"[{directory.name} {i + 1}/{len(rows)}] {row['method']} PPL={result['ppl']}", flush=True)
    print('PPL scoring complete', flush=True)


if __name__ == '__main__':
    main()
