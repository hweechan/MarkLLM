"""Build method comparison CSV/JSON from frozen generations and judge scores."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from evaluation.benchmark_io import (complete_records, digest, read_json, record_path, write_json)


WM = {'textseal', 'target_gumbel', 'speculative_gumbel'}


def fit_threshold(values, alpha):
    values = sorted(values)
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    if rank > len(values) or not values:
        raise ValueError(f'Only {len(values)} valid null calibration documents for alpha={alpha}; collect more')
    return values[rank - 1]


def wilson(successes, n):
    if not n:
        return [None, None]
    z = 1.959963984540054
    value = successes / n
    denominator = 1 + z * z / n
    center = (value + z * z / (2 * n)) / denominator
    half = z * math.sqrt(value * (1 - value) / n + z * z / (4 * n * n)) / denominator
    return [max(0., center - half), min(1., center + half)]


def detection_metrics(positive, negative, calibration, alpha):
    if not positive or not negative:
        raise ValueError('Both held-out classes need valid scores')
    threshold = fit_threshold(calibration, alpha)
    labels = [0] * len(negative) + [1] * len(positive)
    scores = negative + positive
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    # No interpolation/randomized decisions across tied scores at the FPR boundary.
    roc_tpr = float(max(tpr[fpr <= alpha]))
    tp = sum(s > threshold for s in positive)
    fp = sum(s > threshold for s in negative)
    return dict(auroc=float(roc_auc_score(labels, scores)), roc_tpr_at_fpr=roc_tpr,
                target_fpr=alpha, calibrated_tpr=tp / len(positive),
                heldout_fpr=fp / len(negative), threshold=threshold,
                calibration_n=len(calibration), wm_n=len(positive), null_n=len(negative),
                false_positives=fp, true_positives=tp,
                calibrated_tpr_ci95=wilson(tp, len(positive)),
                heldout_fpr_ci95=wilson(fp, len(negative)))


def valid_scores(rows, length, detector):
    values = []
    for row in rows:
        view = row['scores'][length]
        score = view.get(detector) if view is not None else None
        if score is not None:
            if not math.isfinite(score):
                raise ValueError('Nonfinite detection score')
            values.append(float(score))
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--output', default='outputs/benchmark/comparison')
    p.add_argument('--length', default='full')
    p.add_argument('--alpha', type=float, default=0.01)
    p.add_argument('--skip-ppl', action='store_true', help='Detection-only table, explicitly missing the third metric')
    args = p.parse_args()
    if not 0 < args.alpha < 1:
        p.error('alpha must be in (0,1)')
    summaries, shared, shared_judge = [], None, None
    for path in args.runs:
        directory = Path(path)
        manifest, records = complete_records(directory)
        cfg = manifest['configuration']
        if args.length not in ['full'] + list(map(str, cfg['score_lengths'])):
            p.error(f'{directory}: length was not saved during generation')
        common = dict(split_sha256=manifest['split_sha256'],
                      **{key: cfg[key] for key in ('seed', 'temperature', 'top_p', 'max_new_tokens',
                                                   'context_width', 'textseal_alpha', 'textseal_unweighted')})
        if shared is not None and shared != common:
            p.error('Runs have different dataset splits or comparison settings; summarize separately')
        shared = common
        quality_dir = directory / f'quality_{args.length}'
        if not args.skip_ppl:
            quality_manifest = read_json(quality_dir / 'manifest.json')
            if quality_manifest['generation_manifest_sha256'] != digest(directory / 'manifest.json'):
                p.error('PPL generation manifest mismatch')
            judge = quality_manifest['judge']
            if shared_judge is not None and shared_judge != judge:
                p.error('PPL judge settings differ across runs')
            shared_judge = judge
        calibration = [r for r in records if r['split'] == 'calibration']
        negatives = [r for r in records if r['split'] == 'test' and r['method'] == 'target']
        for method in cfg['methods']:
            rows = [r for r in records if r['split'] == 'test' and r['method'] == method]
            result = dict(run=str(directory), model=cfg['target_model'], method=method,
                          draft_model=cfg['draft_model'] if method.startswith('speculative') else None,
                          implementation='MarkLLM TextSeal port' if method == 'textseal' else 'SpeculativeGumbel core',
                          length=args.length, total_test_prompts=len(rows),
                          length_available=sum(r['texts'][args.length] is not None for r in rows),
                          auroc=None, roc_tpr_at_fpr=None, target_fpr=args.alpha,
                          calibrated_tpr=None, heldout_fpr=None, corpus_ppl=None)
            if method in WM:
                detector = {'textseal': 'textseal', 'target_gumbel': 'single_gumbel',
                            'speculative_gumbel': 'speculative_gumbel'}[method]
                result['detector'] = detector
                result.update(detection_metrics(valid_scores(rows, args.length, detector),
                    valid_scores(negatives, args.length, detector),
                    valid_scores(calibration, args.length, detector), args.alpha))
            if not args.skip_ppl:
                quality = []
                for row in rows:
                    q = read_json(quality_dir / f"{row['id']}.{method}.json")
                    if q['generation_sha256'] != digest(record_path(directory, 'test', row['id'], method)):
                        p.error('PPL results do not match saved generation files')
                    quality.append(q)
                count = sum(q['scored_tokens'] for q in quality)
                nll = sum(q['nll_sum'] for q in quality)
                mean = nll / count if count else None
                result.update(corpus_ppl=math.exp(mean) if mean is not None and mean < 709 else None,
                              judge_tokens=count, mean_nll=mean,
                              ppl_valid_documents=sum(q['scored_tokens'] > 0 for q in quality),
                              ppl_empty_or_unavailable=sum(q['scored_tokens'] == 0 for q in quality))
            proposed = sum(r['statistics'].get('proposed_tokens', 0) for r in rows)
            accepted = sum(r['statistics'].get('accepted_tokens', 0) for r in rows)
            tested = sum(r['statistics'].get('acceptance_tests', 0) for r in rows)
            seconds = sum(r['generation_seconds'] for r in rows)
            tokens = sum(r['generated_tokens'] for r in rows)
            result.update(generation_tokens_per_second=tokens / seconds if seconds else None,
                          mean_generated_tokens=tokens / len(rows),
                          accepted_per_proposed=accepted / proposed if proposed else None,
                          accepted_per_tested=accepted / tested if tested else None)
            summaries.append(result)
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / 'summary.json', dict(
        comparison=shared, judge=shared_judge, length=args.length, rows=summaries,
        roc_rule='Maximum observed TPR at FPR <= alpha, no interpolation across ties',
        calibration_rule='Disjoint null documents; ceil((n+1)*(1-alpha)) order statistic, strict >',
        notes=['TextSeal is the repository port, not an exact reproduction of the paper experiments.',
               'Full-length comparison includes EOS length variation. Fixed-length views exclude short outputs independently in each class; inspect coverage.',
               'Wilson intervals describe binomial uncertainty; shared/repeated contexts and dataset dependence are not modeled.',
               'Generation timing excludes detector and judge. Different implementations have not been kernel/precision matched.']))
    fields = list(dict.fromkeys(key for row in summaries for key in row))
    with (destination / 'summary.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    def fmt(x):
        return '—' if x is None else f'{x:.4f}'
    table = ['| Model | Method | AUROC | ROC TPR@FPR≤' + str(args.alpha) + ' | Calibrated TPR | Actual FPR | PPL |',
             '|---|---|---:|---:|---:|---:|---:|']
    for row in summaries:
        table.append('| ' + row['model'] + ' | ' + row['method'] + ' | ' + ' | '.join(
            fmt(row[k]) for k in ('auroc', 'roc_tpr_at_fpr', 'calibrated_tpr', 'heldout_fpr', 'corpus_ppl')) + ' |')
    rendered = '\n'.join(table) + '\n'
    (destination / 'summary.md').write_text(rendered, encoding='utf-8')
    print(rendered)
    print(f'Saved comparison to {destination}')


if __name__ == '__main__':
    main()
