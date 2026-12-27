"""Files shared by the remote benchmark commands; no model imports."""
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    """Atomic checkpoint replacement; one writer per output directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def ensure_manifest(path, manifest):
    path = Path(path)
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError(f'{path}: configuration changed; use a new output directory')
    else:
        write_json(path, manifest)


def read_prompts(directory):
    rows = []
    for split in ('calibration', 'test'):
        path = Path(directory) / f'{split}.jsonl'
        for line in path.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            if row['split'] != split or not row['prompt'].strip():
                raise ValueError(f'Invalid row in {path}')
            rows.append(row)
    ids = [r['id'] for r in rows]
    texts = [' '.join(r['prompt'].split()).casefold() for r in rows]
    if len(ids) != len(set(ids)) or len(texts) != len(set(texts)):
        raise ValueError('Duplicate prompt IDs/text across calibration and test')
    if not all(len(x) == 64 and all(c in '0123456789abcdef' for c in x) for x in ids):
        raise ValueError('Expected SHA256 prompt IDs')
    return rows


def record_path(directory, split, prompt_id, method):
    return Path(directory) / 'records' / split / f'{prompt_id}.{method}.json'


def complete_records(directory):
    manifest = read_json(Path(directory) / 'manifest.json')
    records = []
    for split, ids in manifest['prompt_ids'].items():
        methods = ['target'] if split == 'calibration' else manifest['configuration']['methods']
        for prompt_id in ids:
            for method in methods:
                path = record_path(directory, split, prompt_id, method)
                if not path.exists():
                    raise ValueError(f'Generation is incomplete: missing {path}')
                row = read_json(path)
                if (row['split'], row['id'], row['method']) != (split, prompt_id, method):
                    raise ValueError(f'Record identity mismatch: {path}')
                records.append(row)
    return manifest, records
