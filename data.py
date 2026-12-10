"""Pair TN3K images/masks and preserve the authors' fold-0 train/validation split."""
from pathlib import Path
import csv
import hashlib
import json
import random
import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset


def mask_array(path):
    array = np.asarray(Image.open(path).convert('L'))
    # Some releases store 0/1; the authors' JPG masks use 0/255 with JPEG artifacts.
    threshold = 0 if array.max() <= 1 else 127
    return (array > threshold).astype(np.uint8)


def build_splits(root, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    files = sorted((root / 'trainval-image').glob('*.jpg'), key=lambda x: int(x.stem))
    test_files = sorted((root / 'test-image').glob('*.jpg'), key=lambda x: int(x.stem))
    if len(files) != 2879 or len(test_files) != 614:
        raise ValueError('TN3K file counts do not match the official release.')
    fold = json.loads((root / 'tn3k-trainval-fold0.json').read_text())
    if set(fold['train']) & set(fold['val']) or set(fold['train'] + fold['val']) != set(range(2879)):
        raise ValueError('Invalid fold-0 split.')
    result = {}
    seen = {}
    records = []
    for split, selected in [('train', [files[i] for i in fold['train']]),
                            ('val', [files[i] for i in fold['val']]), ('test', test_files)]:
        result[split] = []
        for image in selected:
            mask = image.parent.parent / image.parent.name.replace('-image', '-mask') / image.name
            if not mask.exists():
                raise FileNotFoundError(mask)
            with Image.open(image) as im, Image.open(mask) as ma:
                if im.size != ma.size:
                    raise ValueError(f'Image/mask dimensions differ: {image.name}')
                width, height = im.size
            image_hash = hashlib.sha256(image.read_bytes()).hexdigest()
            if image_hash in seen and seen[image_hash][0] != split:
                raise ValueError(f'Identical image file across splits: {seen[image_hash]} / {split}:{image.name}')
            seen[image_hash] = (split, image.name)
            row = {'split': split, 'id': image.parent.name + '/' + image.name,
                   'image': str(image.resolve()), 'mask': str(mask.resolve()),
                   'width': width, 'height': height, 'image_sha256': image_hash,
                   'mask_sha256': hashlib.sha256(mask.read_bytes()).hexdigest()}
            result[split].append(row)
            records.append(row)
    with (output / 'split_manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    note = {'counts': {key: len(rows) for key, rows in result.items()},
            'split': 'Authors fold 0, indexing numerically sorted trainval filenames; untouched official test.',
            'patient_disjointness': 'Not established: the distributed fold JSON does not include patient IDs.',
            'duplicate_check': 'No identical compressed image bytes across train/val/test. Near-duplicates not ruled out.',
            'mask_binarization': 'JPEG masks >127; 0/1 masks >0.',
            'train_input': 'RGB / 255, resized to square with bilinear interpolation; masks nearest neighbor.',
            'validation_metric_grid': 'resized input grid', 'test_metric_grid': 'native mask resolution'}
    (output / 'data_audit.json').write_text(json.dumps(note, indent=2), encoding='utf-8')
    return result


class ThyroidDataset(Dataset):
    def __init__(self, records, size=256, augment=False, seed=2026):
        self.records, self.size, self.augment, self.seed = records, size, augment, seed
        self.epoch = 0

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        image = Image.open(row['image']).convert('RGB').resize((self.size, self.size), Image.Resampling.BILINEAR)
        mask = Image.fromarray(mask_array(row['mask']) * 255).resize((self.size, self.size), Image.Resampling.NEAREST)
        if self.augment:
            # Sample-index/epoch RNG makes augmentation identical across all variants.
            rng = random.Random(self.seed + self.epoch * 1000003 + index)
            if rng.random() < .5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            angle = rng.uniform(-10, 10)
            image = image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
            mask = mask.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)
            image = ImageEnhance.Brightness(image).enhance(rng.uniform(.9, 1.1))
        x = torch.from_numpy(np.asarray(image, dtype=np.float32).transpose(2, 0, 1).copy() / 255)
        y = torch.from_numpy((np.asarray(mask) > 127).astype(np.float32)[None].copy())
        return {'image': x, 'mask': y, 'index': index}
