"""Independently recalculate the uploaded experiment's metrics from saved masks."""
from pathlib import Path
from collections import Counter
import argparse
import csv
import hashlib
import json
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run', type=Path, required=True, help='Directory containing results.json and model subdirectories')
parser.add_argument('--data', type=Path, required=True, help='Original TN3K directory containing test-image and test-mask')
parser.add_argument('--output', type=Path, default=Path('verified_output'))
parser.add_argument('--archive', type=Path, help='Optional original uploaded ZIP, to record its SHA256')
args = parser.parse_args()
RUN, DATA, OUT = args.run.resolve(), args.data.resolve(), args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
NAMES = ['unet_bce', 'unet_bce_dice', 'attention_unet_bce_dice']

def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))

def ci(values):
    rng = np.random.default_rng(2026)
    values = np.asarray(values)
    means = values[rng.integers(0, len(values), (2000, len(values)))].mean(axis=1)
    return np.quantile(means, [.025, .975]).tolist()

manifest = rows(RUN / 'split_manifest.csv')
counts = dict(Counter(r['split'] for r in manifest))
assert counts == {'train': 2303, 'val': 576, 'test': 614}
seen = {}
for row in manifest:
    image = DATA / row['id']
    mask = DATA / row['id'].replace('-image/', '-mask/')
    for path, key in [(image, 'image_sha256'), (mask, 'mask_sha256')]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row[key], path
    assert row['image_sha256'] not in seen or seen[row['image_sha256']] == row['split']
    seen[row['image_sha256']] = row['split']
    with Image.open(image) as im, Image.open(mask) as ma:
        assert im.size == ma.size == (int(row['width']), int(row['height']))
fold = json.loads((DATA / 'tn3k-trainval-fold0.json').read_text())
filenames = sorted((DATA / 'trainval-image').glob('*.jpg'), key=lambda p: int(p.stem))
for split in ('train', 'val'):
    assert [r['id'] for r in manifest if r['split'] == split] == ['trainval-image/' + filenames[i].name for i in fold[split]]
lock = json.loads((RUN / 'experiment_config.json').read_text())
for name, digest in lock['source_sha256'].items():
    assert hashlib.sha256((RUN / 'source' / name).read_bytes()).hexdigest() == digest
results = json.loads((RUN / 'results.json').read_text())
assert results['mode'] == 'full'
test = [row for row in manifest if row['split'] == 'test']
recomputed = {}; summaries = {}; summaries_by_name = {r['experiment']: r for r in results['summary']}
area = []
for row in test:
    with Image.open(DATA / row['id'].replace('-image/', '-mask/')) as image:
        a = np.asarray(image.convert('L'))
    area.append(float((a > (0 if a.max() <= 1 else 127)).mean()))
for name in NAMES:
    directory = RUN / name
    exported = rows(directory / 'per_image_metrics.csv')
    assert [r['id'] for r in exported] == [r['id'] for r in test]
    assert len(list((directory / 'predictions').glob('*.png'))) == 614
    values = []
    for row, recorded in zip(test, exported):
        with Image.open(DATA / row['id'].replace('-image/', '-mask/')) as image:
            a = np.asarray(image.convert('L'))
        truth = a > (0 if a.max() <= 1 else 127)
        with Image.open(directory / 'predictions' / (Path(row['id']).stem + '.png')) as image:
            a = np.asarray(image)
        assert set(np.unique(a)) <= {0, 255}
        prediction = a > 0
        assert prediction.shape == truth.shape
        intersection = np.logical_and(prediction, truth).sum()
        dice = float((2 * intersection + 1e-7) / (prediction.sum() + truth.sum() + 1e-7))
        iou = float((intersection + 1e-7) / (np.logical_or(prediction, truth).sum() + 1e-7))
        assert abs(dice - float(recorded['dice'])) < 1e-12
        assert abs(iou - float(recorded['iou'])) < 1e-12
        values.append([dice, iou])
    values = np.asarray(values)
    expected = summaries_by_name[name]
    assert np.allclose(values.mean(0), [expected['mean_dice'], expected['mean_iou']], atol=1e-12, rtol=0)
    assert np.allclose(ci(values[:, 0]), expected['dice_95ci'], atol=1e-12, rtol=0)
    history = rows(directory / 'history.csv')
    assert [int(r['epoch']) for r in history] == list(range(1, 36))
    best = max(history, key=lambda r: float(r['val_dice']))
    assert int(best['epoch']) == expected['checkpoint_epoch']
    trained = json.loads((directory / 'training_summary.json').read_text())
    assert abs(sum(float(r['seconds']) for r in history) - trained['training_and_validation_seconds']) < 1e-8
    recomputed[name] = values
    summaries[name] = {**expected, **trained,
        'dice_median': float(np.median(values[:,0])),
        'dice_below_0_5': int((values[:,0] < .5).sum()),
        'dice_above_0_9': int((values[:,0] >= .9).sum()),
        'training_minutes': trained['training_and_validation_seconds'] / 60}
comparisons = []
for control, treatment, expected in zip(NAMES[:-1], NAMES[1:], results['paired_comparisons']):
    delta = recomputed[treatment][:, 0] - recomputed[control][:, 0]
    assert abs(delta.mean() - expected['mean_dice_difference']) < 1e-12
    assert np.allclose(ci(delta), expected['paired_95ci'], atol=1e-12, rtol=0)
    comparisons.append({**expected, 'improved': int((delta > 1e-10).sum()),
                        'worsened': int((delta < -1e-10).sum()),
                        'unchanged': int((np.abs(delta) <= 1e-10).sum())})
area = np.array(area)
size_groups=[]
for label, group in [('area_lt_5pct', area < .05), ('area_5_to_20pct', (area >= .05) & (area < .2)), ('area_ge_20pct', area >= .2)]:
    size_groups.append({'group': label, 'n': int(group.sum()),
                        **{name: float(recomputed[name][group, 0].mean()) for name in NAMES}})
# Descriptive selection rule: first test image, median attention score,
# and worst attention score. Same image IDs are shown across all methods.
attention_dice = recomputed[NAMES[2]][:, 0]
order = sorted(range(len(test)), key=lambda i: (attention_dice[i], test[i]['id']))
selected = [0, order[len(test)//2], order[0]]
cases = [{'selection': label, 'id': test[i]['id'], 'foreground_fraction': float(area[i]),
          **{name: float(recomputed[name][i, 0]) for name in NAMES}}
         for label, i in zip(['first test ID', 'median attention Dice', 'minimum attention Dice'], selected)]
audit = {'status': 'passed', 'uploaded_zip_sha256': hashlib.sha256(args.archive.read_bytes()).hexdigest() if args.archive else None,
         'run_name': RUN.name, 'counts': counts, 'masks_recomputed': 1842,
         'source_hashes_match': True, 'all_image_and_mask_hashes_match': True,
         'official_fold_0_verified': True, 'no_cross_split_identical_image_bytes': True,
         'metrics_tolerance': 1e-12, 'summaries': summaries, 'comparisons': comparisons,
         'size_groups_exploratory': size_groups, 'cases': cases,
         'total_training_minutes': sum(r['training_minutes'] for r in summaries.values()),
         'environment': json.loads((RUN / 'environment.json').read_text()), 'config': lock['config']}
(OUT / 'verified_results.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False))
with (OUT / 'independent_metrics.csv').open('w', newline='') as stream:
    fields=['id','foreground_fraction']+[n+'_'+metric for n in NAMES for metric in ['dice','iou']]
    writer=csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
    for i,row in enumerate(test):
        writer.writerow({'id':row['id'],'foreground_fraction':area[i],
                         **{n+'_'+m: recomputed[n][i,j] for n in NAMES for j,m in enumerate(['dice','iou'])}})
print(json.dumps(audit, indent=2, ensure_ascii=False))
