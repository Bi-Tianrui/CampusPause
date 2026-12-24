"""Immutable, identifier-only split and development-only survey acquisition."""
import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / 'data/manifest'
RAW = ROOT / 'data/raw/dev'
REPO = 'HAI-lab-UVA/Human-Rhythms-Dataset'
REV = '3fe83300ca9726a1ff6755d235347bc63a976022'
FOLDER = 'Cleaned_Raw_Data/Surveys/Daily_Surveys'
DIRECTORY_URL = f'https://api.github.com/repos/{REPO}/contents/{FOLDER}?ref={REV}'


def partition(ids):
    """Shuffle once before inspecting any responses. Return sorted access lists."""
    ids = sorted(ids)
    if len(ids) != 165 or len(set(ids)) != 165 or not all(
            re.fullmatch('[a-z0-9]{3}', pid) for pid in ids):
        raise ValueError('Expected exactly 165 unique identifiers.')
    random.Random(42).shuffle(ids)
    return sorted(ids[33:]), sorted(ids[:33])


def reduced_manifest(listing):
    objects = {}
    for obj in listing:
        name = obj['name']
        if (obj['type'] != 'file' or not re.fullmatch('[a-z0-9]{3}[.]csv', name)
                or obj['path'] != f'{FOLDER}/{name}'
                or not re.fullmatch('[0-9a-f]{40}', obj['sha'])
                or name[:3] in objects):
            raise ValueError('Unexpected directory entry.')
        objects[name[:3]] = obj['sha']
    dev, sealed = partition(objects)
    return {'repo': REPO, 'revision': REV, 'source': DIRECTORY_URL,
            'algorithm': 'Python random.Random(42).shuffle(sorted(ids)); first 33 held out',
            'dev_git_blobs': {pid: objects[pid] for pid in dev},
            'sealed_ids': sealed}


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, indent=2) + '\n').encode('ascii')


SPLIT_SHA256 = '7d19865ef117dca81fe8f1106cb25618fbb29d44f1f3501613af96c6e9bc2d25'


def access():
    payload = (META / 'split.json').read_bytes()
    if hashlib.sha256(payload).hexdigest() != SPLIT_SHA256:
        raise ValueError('Frozen split has changed.')
    m = json.loads(payload)
    dev, sealed = m['dev_git_blobs'], m['sealed_ids']
    if (sorted(dev), sealed) != partition(list(dev) + sealed) or m['revision'] != REV:
        raise ValueError('Invalid split or release.')
    return dev, sealed


def acquire(pid, folder=RAW):
    dev, _ = access()
    if pid not in dev:
        raise PermissionError('Only development participants are accessible.')
    return _get_dev_file(pid, dev[pid], folder)


def unpack(blob, get_object):
    if not blob.startswith(b'version '):
        return blob
    pointer = re.fullmatch(
        rb'version https://git-lfs\.github\.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n?',
        blob)
    if not pointer:
        raise ValueError('Invalid LFS pointer')
    raw = get_object()
    if len(raw) != int(pointer[2]) or hashlib.sha256(raw).hexdigest() != pointer[1].decode():
        raise ValueError('LFS integrity failure')
    return raw


def _request(url):
    import subprocess
    return subprocess.check_output([
        'curl', '-q', '--fail', '--show-error', '--silent', '--location',
        '--proto', '=https', '--proto-redir', '=https', '--connect-timeout', '12',
        '--max-time', '45', '--retry', '2', '--retry-delay', '1', url], timeout=155)


def _save(path, payload):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_bytes(payload)
    temp.replace(path)


def _get_dev_file(pid, git_sha, folder, *, offline=False):
    base = f'{REPO}/{REV}/{FOLDER}/{pid}.csv'
    target = folder / f'{pid}.csv'
    pointer = folder / f'{pid}.lfs'
    cached = target.is_file()
    if not cached and offline:
        raise FileNotFoundError(f'No validated local file for {pid}')
    if target.is_symlink() or pointer.is_symlink():
        raise ValueError('Unexpected link in survey directory')
    blob = ((pointer if pointer.is_file() else target).read_bytes() if cached
            else _request(f'https://raw.githubusercontent.com/{base}'))
    # Verify the Git object as listed by the API, including LFS pointer files.
    header = f'blob {len(blob)}\0'.encode()
    if hashlib.sha1(header + blob).hexdigest() != git_sha:
        raise ValueError(f'Git blob mismatch: {pid}')
    lfs = blob.startswith(b'version ')
    raw = unpack(blob, lambda: target.read_bytes() if cached else
                 _request(f'https://media.githubusercontent.com/media/{base}'))
    if not raw.decode('utf-8-sig').startswith('PID,ResponseID,StartDate,EndDate,'):
        raise ValueError('Not the expected survey schema')
    if not cached:
        if lfs:
            _save(pointer, blob)
        _save(target, raw)
    return {'pid': pid, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(),
            'git_sha': git_sha, 'lfs': lfs}


def verify_dev():
    dev, _ = access()
    if {p.stem for p in RAW.glob('*.csv')} != set(dev):
        raise ValueError('Raw directory must contain exactly the 132 development files.')
    if any(p.stem not in dev for p in RAW.glob('*.lfs')):
        raise ValueError('Unexpected LFS file')
    rows = [_get_dev_file(i, dev[i], RAW, offline=True) for i in sorted(dev)]
    if (META / 'files.json').read_bytes() != canonical(rows):
        raise ValueError('Audit receipt mismatch.')
    return rows


def fetch():
    from concurrent.futures import ThreadPoolExecutor, as_completed
    dev, _ = access()
    RAW.mkdir(parents=True, exist_ok=True)
    failures = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {pool.submit(acquire, i): i for i in dev}
        rows = []
        for j, task in enumerate(as_completed(jobs), start=1):
            try:
                rows.append(task.result())
            except Exception as exc:
                failures.append((jobs[task], str(exc)))
            if j % 20 == 0 or j == len(jobs):
                print(f'{j}/{len(dev)} processed, {len(failures)} failed.', flush=True)
    if failures:
        raise RuntimeError(f'{len(failures)} download failures: {failures[:2]}')
    receipt = META / 'files.json'
    data = canonical(sorted(rows, key=lambda x: x['pid']))
    if receipt.exists() and receipt.read_bytes() != data:
        raise ValueError('New receipts differ from previous download.')
    _save(receipt, data)
    verified = verify_dev()
    print('Verified:', len(verified), 'LFS:', sum(r['lfs'] for r in verified))


if __name__ == '__main__':
    fetch()
