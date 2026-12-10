"""Evaluate frozen best-validation checkpoints at native image resolution."""
from pathlib import Path
import csv
import json
import time
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import ThyroidDataset, mask_array
from models import SmallUNet
from train import synchronize


def binary_metrics(prediction, truth):
    prediction, truth = prediction.astype(bool), truth.astype(bool)
    intersection = np.logical_and(prediction, truth).sum()
    total = prediction.sum() + truth.sum()
    union = np.logical_or(prediction, truth).sum()
    return {'dice': float((2 * intersection + 1e-7) / (total + 1e-7)),
            'iou': float((intersection + 1e-7) / (union + 1e-7))}


def interval(values, seed=2026):
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    sampled = values[rng.integers(0, len(values), (2000, len(values)))].mean(axis=1)
    return list(map(float, np.quantile(sampled, [.025, .975])))


@torch.no_grad()
def evaluate_one(records, config, device, name, attention, directory):
    model = SmallUNet(config['base_channels'], attention).to(device)
    checkpoint = torch.load(directory / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model']); model.eval()
    dataset = ThyroidDataset(records, config['image_size'])
    predictions = directory / 'predictions'; predictions.mkdir(exist_ok=True)
    scores = []
    for index, row in enumerate(records):
        x = dataset[index]['image'][None].to(device)
        probability = model(x).sigmoid()
        probability = F.interpolate(probability, size=(row['height'], row['width']),
                                    mode='bilinear', align_corners=False)
        prediction = probability[0, 0].cpu().numpy() >= .5
        truth = mask_array(row['mask'])
        scores.append({'id': row['id'], **binary_metrics(prediction, truth)})
        Image.fromarray(prediction.astype(np.uint8) * 255).save(predictions / (Path(row['id']).stem + '.png'))
    with (directory / 'per_image_metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['id', 'dice', 'iou']); writer.writeheader(); writer.writerows(scores)
    # Fixed batch-one forward timing excludes data loading and transfers.
    x = dataset[0]['image'][None].to(device)
    for _ in range(5): model(x)
    synchronize(device); begin = time.perf_counter()
    for _ in range(30): model(x)
    synchronize(device)
    latency = (time.perf_counter() - begin) / 30 * 1000
    summary = {'experiment': name, 'checkpoint_epoch': checkpoint['epoch'],
               'mean_dice': float(np.mean([r['dice'] for r in scores])),
               'mean_iou': float(np.mean([r['iou'] for r in scores])),
               'dice_95ci': interval([r['dice'] for r in scores]),
               'forward_ms_batch1': latency, 'evaluated_images': len(scores),
               'metric_grid': 'native image/mask resolution', 'threshold': .5,
               'evaluation_split': 'official test' if config['mode'] == 'full' else 'validation-only smoke subset',
               'parameters': sum(p.numel() for p in model.parameters())}
    (directory / 'evaluation_summary.json').write_text(json.dumps(summary, indent=2))
    indices = list(range(min(3, len(records))))
    worst = sorted(range(len(scores)), key=lambda i: scores[i]['dice'])
    for index in worst:
        if index not in indices: indices.append(index)
        if len(indices) == min(6, len(records)): break
    fig, axes = plt.subplots(len(indices), 4, figsize=(12, 3 * len(indices)), squeeze=False)
    for position, index in enumerate(indices):
        row, score = records[index], scores[index]
        image = np.asarray(Image.open(row['image']).convert('RGB'))
        truth = mask_array(row['mask'])
        prediction = np.asarray(Image.open(predictions / (Path(row['id']).stem + '.png'))) > 0
        panels = [image, truth, prediction, image]
        titles = [f"{'Fixed' if position < 3 else 'Worst'}: {Path(row['id']).name}",
                  'Ground truth', f"Prediction | Dice {score['dice']:.3f}", 'Green: GT / Red: prediction']
        for ax, panel, title in zip(axes[position], panels, titles):
            ax.imshow(panel, cmap='gray'); ax.set_title(title, fontsize=9); ax.axis('off')
        if truth.min() != truth.max(): axes[position, 3].contour(truth, levels=[.5], colors=['lime'], linewidths=.8)
        if prediction.min() != prediction.max(): axes[position, 3].contour(prediction, levels=[.5], colors=['red'], linewidths=.8)
    fig.suptitle(name); fig.tight_layout(); fig.savefig(directory / 'segmentation_examples.png', dpi=150); plt.close(fig)
    del model
    return summary, scores


def evaluate_all(records, config, device, experiments, output):
    output = Path(output)
    summaries, per_image = [], {}
    for name, attention, _ in experiments:
        summary, scores = evaluate_one(records, config, device, name, attention, output / name)
        summaries.append(summary); per_image[name] = scores
        print(json.dumps(summary, indent=2), flush=True)
    with (output / 'results.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0])); writer.writeheader(); writer.writerows(summaries)
    comparisons = []
    pairs = [('unet_bce_dice', 'unet_bce'), ('attention_unet_bce_dice', 'unet_bce_dice')]
    for treatment, control in pairs:
        if treatment not in per_image or control not in per_image: continue
        assert [r['id'] for r in per_image[treatment]] == [r['id'] for r in per_image[control]]
        difference = np.array([a['dice'] - b['dice'] for a, b in zip(per_image[treatment], per_image[control])])
        comparisons.append({'comparison': treatment + ' minus ' + control,
                            'mean_dice_difference': float(difference.mean()), 'paired_95ci': interval(difference)})
    result = {'mode': config['mode'], 'summary': summaries, 'paired_comparisons': comparisons,
              'bootstrap': '2000 image-level resamples; no correction for multiple comparisons.',
              'limitations': 'One training seed. Image-level intervals exclude training randomness and patient clustering. Patient IDs unavailable.'}
    (output / 'results.json').write_text(json.dumps(result, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, _, _ in experiments:
        with (output / name / 'history.csv').open() as stream: history = list(csv.DictReader(stream))
        epochs = [int(row['epoch']) for row in history]
        axes[0].plot(epochs, [float(r['train_loss']) for r in history], label=name)
        axes[1].plot(epochs, [float(r['val_dice']) for r in history], label=name)
    axes[0].set(title='Training objective (loss definitions differ)', xlabel='Epoch', ylabel='Loss')
    axes[1].set(title='Validation Dice at input resolution', xlabel='Epoch', ylabel='Dice', ylim=(0, 1))
    for ax in axes: ax.grid(alpha=.2); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(output / 'training_curves.png', dpi=180); plt.close(fig)
    return result
