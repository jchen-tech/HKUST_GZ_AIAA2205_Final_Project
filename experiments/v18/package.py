"""Package the locked V18 recipe together with the team's complete V17 weights."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.v18.evaluate import BASELINE, SYSTEMS


V17_SHA256 = '2ba9c1ec3c2d77e7512e06edf66a2c965d187e78177223aae48d090095723e58'
MODEL_SIZE_LIMIT = 200_000_000


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


@contextmanager
def temporary_output(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        yield path
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)


def locked_recipe(run, results):
    manifest = read_json(run / 'validation_manifest.json')
    lock = read_json(results / 'selection.json')
    report = read_json(results / 'scores.json')
    hashes = manifest['sha256']
    if manifest['checkpoint_sha256'] != V17_SHA256 or hashes != lock['prediction_sha256']:
        raise ValueError('The validation run and selection must refer to the same V17 model and predictions')
    if set(hashes) != set(SYSTEMS) or lock['baseline'] != BASELINE or report['baseline'] != BASELINE:
        raise ValueError('Unexpected validation candidate set or baseline')
    if lock['images'] != 1500 or report['selection']['images'] != 1500 or report['confirmation']['images'] != 1000:
        raise ValueError('Unexpected validation partition sizes')
    means = lock['selection_means']
    if set(means) != set(SYSTEMS) or any(not math.isfinite(means[name]) for name in SYSTEMS):
        raise ValueError('Incomplete or nonfinite selection scores')
    selected = max(SYSTEMS, key=means.get)
    if (selected != lock['selected'] or selected != report['selected']
            or hashes[selected] != lock['selected_sha256'] or hashes[BASELINE] != lock['baseline_sha256']):
        raise ValueError('Selection disagrees with its locked rule or prediction hashes')
    deployed = BASELINE
    if selected != BASELINE:
        delta = report['confirmation']['systems'][selected]['vs_v17']['mean_delta']
        if not math.isfinite(delta):
            raise ValueError('Nonfinite confirmation delta')
        if delta > 0:
            deployed = selected
    if deployed != report['deployed'] or hashes[deployed] != report['deployed_csv_sha256']:
        raise ValueError('Deployment differs from the confirmation rule or its prediction hash')
    for name in {BASELINE, selected, deployed}:
        if digest(run / f'validation_{name}.csv') != hashes[name]:
            raise ValueError(f'Validation CSV changed after scoring: {name}')
    return dict(system=deployed, base_sha256=V17_SHA256, validation_sha256=hashes[deployed])


def validate_recipe(recipe):
    if recipe['system'] not in SYSTEMS or recipe['base_sha256'] != V17_SHA256:
        raise ValueError('Upgrade must target a supported V18 configuration and the original V17 checkpoint')
    value = recipe['validation_sha256']
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('Invalid validation prediction hash in upgrade')


def assemble(source, output, recipe):
    validate_recipe(recipe)
    import torch
    state = torch.load(source, map_location='cpu', weights_only=True)
    if state.get('v17', {}).get('system') != 'keywords' or 'v18' in state:
        raise ValueError('Expected the published V17 keyword model')
    state['v18'] = recipe  # The V17 fallback also records the selected inference mode.
    with temporary_output(output) as tmp:
        # Passing a file object keeps the archive name independent of the temp path.
        with tmp.open('wb') as stream:
            torch.save(state, stream)
        if not 0 < tmp.stat().st_size < MODEL_SIZE_LIMIT:
            raise ValueError('Complete checkpoint must be smaller than 200,000,000 bytes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('model/final_model.pt'))
    parser.add_argument('--results', type=Path, default=Path('results/v18'))
    parser.add_argument('--run', type=Path, default=Path('runs/v18'))
    parser.add_argument('--output', type=Path, default=Path('runs/v18-selected/model/final_model.pt'))
    parser.add_argument('--assemble', action='store_true', help='Rebuild from the saved upgrade.json')
    args = parser.parse_args()
    upgrade = args.results / 'upgrade.json'
    if len({p.resolve() for p in (args.source, args.output, upgrade)}) != 3:
        parser.error('Source, output and upgrade file must use distinct paths')
    if digest(args.source) != V17_SHA256:
        raise ValueError('Supply the original published V17 checkpoint; see results/v17/verify_manifest.json')
    recipe = read_json(upgrade) if args.assemble else locked_recipe(args.run, args.results)
    assemble(args.source, args.output, recipe)
    if not args.assemble:
        with temporary_output(upgrade) as tmp:
            tmp.write_text(json.dumps(recipe, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(system=recipe['system'], output=str(args.output), bytes=args.output.stat().st_size,
                          model_sha256=digest(args.output)), indent=2))


if __name__ == '__main__':
    main()
