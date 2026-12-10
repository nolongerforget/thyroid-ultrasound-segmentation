"""Matched training experiments with validation-only checkpoint selection."""
from pathlib import Path
import copy
import csv
import gc
import hashlib
import json
import platform
import random
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from data import ThyroidDataset, build_splits
from models import SmallUNet

EXPERIMENTS = [('unet_bce', False, 'bce'), ('unet_bce_dice', False, 'bce_dice'),
               ('attention_unet_bce_dice', True, 'bce_dice')]


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def synchronize(device):
    if device.type == 'cuda': torch.cuda.synchronize()
    elif device.type == 'mps': torch.mps.synchronize()


def loss_value(logits, target, kind):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    if kind == 'bce': return bce
    probability = logits.sigmoid()
    axes = (1, 2, 3)
    dice = (2 * (probability * target).sum(axes) + 1) / (probability.sum(axes) + target.sum(axes) + 1)
    return .5 * bce + .5 * (1 - dice.mean())


def hard_scores(logits, target):
    prediction, truth = logits.sigmoid() >= .5, target > .5
    axes = (1, 2, 3)
    intersection = (prediction & truth).sum(axes).float()
    total = prediction.sum(axes) + truth.sum(axes)
    union = (prediction | truth).sum(axes)
    return ((2 * intersection + 1e-7) / (total + 1e-7),
            (intersection + 1e-7) / (union + 1e-7))


@torch.no_grad()
def validate(model, loader, device, kind):
    model.eval(); losses, dices, ious = [], [], []
    for batch in loader:
        x, y = batch['image'].to(device), batch['mask'].to(device)
        logits = model(x)
        losses.extend([float(loss_value(logits, y, kind))] * len(x))
        dice, iou = hard_scores(logits, y)
        dices.extend(dice.cpu().tolist()); ious.extend(iou.cpu().tolist())
    return {'val_loss': float(np.mean(losses)), 'val_dice': float(np.mean(dices)), 'val_iou': float(np.mean(ious))}


def atomic_checkpoint(data, path):
    temporary = path.with_suffix('.tmp')
    torch.save(data, temporary)
    temporary.replace(path)


def write_history(history, path):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0])); writer.writeheader(); writer.writerows(history)


def run_one(config, splits, directory, name, attention, kind, device):
    directory.mkdir(parents=True, exist_ok=True)
    seed_everything(config['seed'])
    model = SmallUNet(config['base_channels'], attention).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5, patience=3)
    training = ThyroidDataset(splits['train'], config['image_size'], True, config['seed'])
    validation = ThyroidDataset(splits['val'], config['image_size'])
    history, best, stale, start_epoch = [], -1., 0, 0
    checkpoint = directory / 'last.pt'
    if checkpoint.exists():
        # The only checkpoints loaded here are produced locally by this project.
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        history, best, stale, start_epoch = saved['history'], saved['best'], saved['stale'], saved['epoch'] + 1
        print(f'{name}: resume at epoch {start_epoch + 1}', flush=True)
    valid_loader = DataLoader(validation, batch_size=config['batch_size'], shuffle=False,
                              num_workers=config['workers'], pin_memory=device.type == 'cuda')
    for epoch in range(start_epoch, config['epochs']):
        if stale >= config['patience']: break
        training.epoch = epoch
        generator = torch.Generator().manual_seed(config['seed'] + epoch)
        loader = DataLoader(training, batch_size=config['batch_size'], shuffle=True, generator=generator,
                            num_workers=config['workers'], pin_memory=device.type == 'cuda')
        model.train(); accumulated = 0.; count = 0
        synchronize(device); begin = time.perf_counter()
        for batch in loader:
            x, y = batch['image'].to(device), batch['mask'].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_value(model(x), y, kind)
            if not torch.isfinite(loss): raise RuntimeError('Non-finite training loss; stop and inspect logs.')
            loss.backward(); optimizer.step()
            accumulated += float(loss.detach()) * len(x); count += len(x)
        stats = validate(model, valid_loader, device, kind)
        synchronize(device)
        row = {'epoch': epoch + 1, 'train_loss': accumulated / count, **stats,
               'learning_rate': optimizer.param_groups[0]['lr'], 'seconds': time.perf_counter() - begin}
        history.append(row)
        scheduler.step(stats['val_dice'])
        if stats['val_dice'] > best + 1e-6:
            best, stale = stats['val_dice'], 0
            atomic_checkpoint({'model': model.state_dict(), 'epoch': epoch + 1,
                               'val_dice': best, 'config': config, 'attention': attention,
                               'loss': kind}, directory / 'best.pt')
        else: stale += 1
        atomic_checkpoint({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                           'scheduler': scheduler.state_dict(), 'epoch': epoch, 'history': history,
                           'best': best, 'stale': stale}, checkpoint)
        write_history(history, directory / 'history.csv')
        print(f"{name} | {epoch+1:02}/{config['epochs']} | loss={row['train_loss']:.4f} | "
              f"val Dice={row['val_dice']:.4f} | {row['seconds']:.1f}s", flush=True)
    summary = {'name': name, 'attention': attention, 'loss': kind, 'parameters': sum(p.numel() for p in model.parameters()),
               'epochs_completed': len(history), 'best_val_dice': best,
               'training_and_validation_seconds': sum(x['seconds'] for x in history)}
    (directory / 'training_summary.json').write_text(json.dumps(summary, indent=2))
    del model, optimizer, scheduler, valid_loader
    gc.collect()
    if device.type == 'cuda': torch.cuda.empty_cache()
    elif device.type == 'mps': torch.mps.empty_cache()
    return summary


def run_training(data_root, output, config):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    source_files = ['models.py', 'data.py', 'train.py', 'evaluate.py']
    source_hashes = {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest() for name in source_files}
    locked = {'config': config, 'source_sha256': source_hashes}
    lock = output / 'experiment_config.json'
    if lock.exists() and json.loads(lock.read_text()) != locked:
        raise RuntimeError('Configuration/code changed. Use a new output directory to avoid mixing experiments.')
    lock.write_text(json.dumps(locked, indent=2))
    splits = build_splits(data_root, output)
    if config['mode'] == 'smoke':
        splits = {'train': splits['train'][:64], 'val': splits['val'][:32], 'test': splits['val'][:32]}
    if config['device'] == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    else: device = torch.device(config['device'])
    if config['mode'] == 'full' and device.type == 'cpu':
        raise RuntimeError('Formal training requires a GPU. On Kaggle enable Settings → Accelerator → GPU.')
    environment = {'torch': torch.__version__, 'numpy': np.__version__, 'python': platform.python_version(),
                   'platform': platform.platform(), 'device': str(device),
                   'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else str(device),
                   'cuda': torch.version.cuda, 'gpu_count': torch.cuda.device_count(),
                   'used_gpu_count': 1 if device.type == 'cuda' else 0,
                   'actual_split_counts': {k: len(v) for k, v in splits.items()},
                   'note': 'Single GPU; seed controls software RNGs, but exact cross-platform determinism is not guaranteed.'}
    (output / 'environment.json').write_text(json.dumps(environment, indent=2))
    print(json.dumps(environment, indent=2), flush=True)
    selected = EXPERIMENTS if config['mode'] == 'full' else [EXPERIMENTS[1]]
    for name, attention, kind in selected:
        run_one(config, splits, output / name, name, attention, kind, device)
    return splits, device, selected
