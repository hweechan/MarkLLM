"""Freeze disjoint document splits from the repository's existing C4 subset."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from evaluation.benchmark_io import digest, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='dataset/c4/processed_c4.json')
    p.add_argument('--calibration-size', type=int, default=1000)
    p.add_argument('--test-size', type=int, default=1000)
    p.add_argument('--seed', type=int, default=2027)
    p.add_argument('--output', default='outputs/benchmark/c4')
    args = p.parse_args()
    if min(args.calibration_size, args.test_size) < 1:
        p.error('Split sizes must be positive')
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        p.error('Output directory is not empty; reuse its frozen files or choose a new directory')
    rows, seen, duplicate_count = [], set(), 0
    source_count = 0
    with Path(args.source).open(encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            source_count += 1
            item = json.loads(line)
            text = item['prompt'].strip()
            normalized = ' '.join(text.split()).casefold()
            if not normalized:
                continue
            if normalized in seen:
                duplicate_count += 1
                continue
            seen.add(normalized)
            rows.append(dict(id=hashlib.sha256(normalized.encode()).hexdigest(),
                             prompt=text, source_line=line_number))
    needed = args.calibration_size + args.test_size
    if len(rows) < needed:
        p.error(f'Need {needed} unique prompts, source has {len(rows)}')
    random.Random(args.seed).shuffle(rows)
    output.mkdir(parents=True, exist_ok=True)
    selected = {'calibration': rows[:args.calibration_size],
                'test': rows[args.calibration_size:needed]}
    for split, values in selected.items():
        with (output / f'{split}.jsonl').open('w', encoding='utf-8') as handle:
            for row in values:
                handle.write(json.dumps({**row, 'split': split}, ensure_ascii=False) + '\n')
    write_json(output / 'manifest.json', dict(
        dataset='MarkLLM bundled processed C4 subset', source=str(Path(args.source).resolve()),
        source_sha256=digest(args.source), source_rows=source_count,
        unique_prompts=len(rows), exact_normalized_duplicates_removed=duplicate_count,
        split_seed=args.seed, counts={s: len(v) for s, v in selected.items()},
        split_sha256={s: digest(output / f'{s}.jsonl') for s in selected},
        task='Raw document continuation from existing prompt; reference completion is not fed to generator',
        provenance_note='Repository subset, not claimed to be the official C4 validation split or the TextSeal paper sample',
        deduplication='Normalized exact prompt matching only; near-duplicate documents may remain'))
    print(f'Wrote frozen C4 splits to {output}', flush=True)


if __name__ == '__main__':
    main()
