"""Fetch the authors' TN3K archives; verify blobs before extraction."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import time
import urllib.request

REFERENCE = Path(__file__).parent / 'reference'
DIRECTORIES = {'trainval-image': 2879, 'trainval-mask': 2879,
               'test-image': 614, 'test-mask': 614}


def verified(path, entry):
    if not path.exists() or path.stat().st_size != entry['bytes']:
        return False
    data = path.read_bytes()
    digest = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
    return digest == entry['git_sha1']


def fetch(entry, archives):
    target = archives / entry['name']
    if verified(target, entry):
        return target
    error = None
    for attempt in range(3):
        try:
            request = urllib.request.Request(entry['url'], headers={'User-Agent': 'TN3K-course-project'})
            temporary = target.with_suffix('.partial')
            with urllib.request.urlopen(request, timeout=90) as source, temporary.open('wb') as stream:
                shutil.copyfileobj(source, stream)
            if not verified(temporary, entry):
                raise ValueError('Archive integrity check failed: ' + entry['name'])
            temporary.replace(target)
            print('Verified download:', target.name, flush=True)
            return target
        except Exception as exc:
            error = exc
            time.sleep(attempt + 1)
    raise RuntimeError(f'Download failed for {target.name}. Check Internet=On; rerun to reuse completed files.') from error


def prepare(destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    archives = destination / 'archives'
    archives.mkdir(exist_ok=True)
    root = destination / 'tn3k'
    root.mkdir(exist_ok=True)
    entries = json.loads((REFERENCE / 'archive_manifest.json').read_text())
    if not all(len(list((root / name).glob('*.jpg'))) == count for name, count in DIRECTORIES.items()):
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda entry: fetch(entry, archives), entries))
        unrar = shutil.which('unrar')
        seven = shutil.which('7z') or shutil.which('7zz')
        for filename in ['trainval-image.part1.rar', 'trainval-mask.rar',
                         'test-image.part1.rar', 'test-mask.rar']:
            if unrar:
                command = [unrar, 'x', '-o+', '-idq', str(archives / filename), str(root) + '/']
            elif seven:
                command = [seven, 'x', '-y', '-bd', '-o' + str(root), str(archives / filename)]
            else:
                raise RuntimeError('Install unrar, then rerun. Kaggle setup cell handles this installation.')
            print('Extracting:', filename, flush=True)
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    for name, expected in DIRECTORIES.items():
        actual = len(list((root / name).glob('*.jpg')))
        if actual != expected:
            raise ValueError(f'{name}: expected {expected} files, got {actual}. Do not train on a partial download.')
    shutil.copyfile(REFERENCE / 'tn3k-trainval-fold0.json', root / 'tn3k-trainval-fold0.json')
    print('Dataset ready:', root, flush=True)
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    prepare(parser.parse_args().destination)
