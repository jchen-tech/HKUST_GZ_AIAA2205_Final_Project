"""Compare V18 candidates against V17 with a locked 1,500/1,000 selection split."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.v17.evaluate import SALT, lock_selection, score_partition, sha256
from score_validation import keyword_summary, paired_summary, read_descriptions


BASELINE = 'v17'
SYSTEMS = (BASELINE, 'lean', 'view', 'grounded', 'fused')  # Baseline wins exact selection ties.


def select(scores):
    means = {name: float(scores[name].mean(dtype=np.float64)) for name in SYSTEMS}
    return max(SYSTEMS, key=means.get), means


def deployment(selected, confirmation):
    delta = confirmation[selected].astype(np.float64) - confirmation[BASELINE]
    return selected if delta.mean() > 0 else BASELINE


def describe(scores, records, labels, ids):
    references = [labels[key] for key in ids]
    systems = {}
    for name, values in scores.items():
        captions = [records[name][key] for key in ids]
        stats = dict(mean_cosine=float(values.mean(dtype=np.float64)),
                     keyword_overlap=keyword_summary(captions, references))
        if name != BASELINE:
            paired = paired_summary(values, scores[BASELINE])
            low, high = paired['paired_bootstrap_ci95']
            paired['interval_includes_zero'] = low <= 0 <= high
            stats['vs_v17'] = paired
            stats['changed_captions'] = sum(text != records[BASELINE][key]
                                            for key, text in zip(ids, captions, strict=True))
        systems[name] = stats
    return dict(images=len(ids), systems=systems)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pred-dir', type=Path, default=Path('runs/v18'))
    parser.add_argument('--out', type=Path, default=Path('results/v18'))
    parser.add_argument('--data', type=Path, default=Path('AIAA2205Project'))
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda', 'mps'), default='auto')
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Batch size must be positive')

    labels_path = args.data / 'Validation_Labels.csv'
    labels_hash = sha256(labels_path)
    labels = read_descriptions(labels_path, labels=True)
    if len(labels) != 2500:
        raise ValueError('Expected 2,500 unique reference IDs')
    paths = {name: args.pred_dir / f'validation_{name}.csv' for name in SYSTEMS}
    hashes = {name: sha256(path) for name, path in paths.items()}
    records = {name: read_descriptions(path) for name, path in paths.items()}
    for name, rows in records.items():
        if rows.keys() != labels.keys():
            raise ValueError(f'{name} IDs do not match the complete validation split')
    ids = sorted(labels, key=lambda key: hashlib.sha256((SALT + key).encode()).digest())
    development, confirmation = ids[:1500], ids[1500:]

    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(2)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    evaluator = args.data / 'Text_Embedding_Model'
    tokenizer = AutoTokenizer.from_pretrained(evaluator, local_files_only=True)
    model = AutoModel.from_pretrained(evaluator, local_files_only=True).eval().to(device)
    args.out.mkdir(parents=True, exist_ok=True)

    first = score_partition(records, labels, development, tokenizer, model, device, args.batch_size)
    selected, means = select(first)
    lock_selection(args.out / 'selection.json', dict(
        baseline=BASELINE, selected=selected, images=len(development),
        prediction_sha256=hashes, labels_sha256=labels_hash,
        selected_sha256=hashes[selected], baseline_sha256=hashes[BASELINE], selection_means=means,
        selection_ids_sha256=hashlib.sha256('\n'.join(development).encode()).hexdigest()))
    print(f'Locked {selected} on {len(development)} development images', flush=True)

    second = score_partition(records, labels, confirmation, tokenizer, model, device, args.batch_size)
    deployed = deployment(selected, second)
    whole = {name: np.concatenate((first[name], second[name])) for name in SYSTEMS}
    report = dict(baseline=BASELINE, selected=selected, deployed=deployed,
                  deployed_csv_sha256=hashes[deployed], selection=describe(first, records, labels, development),
                  confirmation=describe(second, records, labels, confirmation),
                  full=describe(whole, records, labels, ids))
    if labels_hash != sha256(labels_path) or hashes != {n: sha256(p) for n, p in paths.items()}:
        raise ValueError('An evaluation input changed during scoring')

    pairs = args.out / 'validation_pairs.csv'
    tmp = pairs.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['image_id', 'partition', *SYSTEMS])
        for i, key in enumerate(ids):
            writer.writerow([key, 'selection' if i < len(development) else 'confirmation',
                             *(float(whole[n][i]) for n in SYSTEMS)])
    tmp.replace(pairs)
    summary = args.out / 'scores.json'
    tmp = summary.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    tmp.replace(summary)
    print(json.dumps(dict(selected=selected, deployed=deployed,
                          full={n: s['mean_cosine'] for n, s in report['full']['systems'].items()},
                          confirmation_vs_v17=report['confirmation']['systems'][selected].get('vs_v17')), indent=2))


if __name__ == '__main__':
    main()
