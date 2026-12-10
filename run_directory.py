"""Choose a compatible experiment directory without altering earlier runs."""
from pathlib import Path
import hashlib
import json

SOURCE_FILES = ('models.py', 'data.py', 'train.py', 'evaluate.py')


def experiment_signature(config, source=None):
    source = Path(source) if source is not None else Path(__file__).parent
    # Keep the schema identical to the existing trainer's configuration lock.
    return {'config': json.loads(json.dumps(config)),
            'source_sha256': {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                              for name in SOURCE_FILES}}


def matches(directory, signature):
    try:
        return json.loads((directory / 'experiment_config.json').read_text()) == signature
    except (OSError, ValueError):
        return False


def select_output(work, config, source=None):
    if config.get('mode') not in {'smoke', 'full'}:
        raise ValueError("mode must be 'smoke' or 'full'. Rerun the configuration cell.")
    work = Path(work)
    signature = experiment_signature(config, source)
    prefix = 'thyroid_results_' + config['mode']
    legacy = work / prefix
    if matches(legacy, signature):
        return legacy
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    numbered = 0
    while True:
        suffix = '' if numbered == 0 else '_' + str(numbered)
        directory = work / (prefix + '_' + digest + suffix)
        if matches(directory, signature):
            return directory
        if not directory.exists():
            directory.mkdir(parents=True)
            (directory / 'experiment_config.json').write_text(json.dumps(signature, indent=2))
            return directory
        # Unlocked, malformed or mismatched existing data is left untouched.
        numbered += 1
