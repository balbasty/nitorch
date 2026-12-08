"""Reproducible download of the Exp 4 real-data subsets (zenodo only).

Usage:
    python -I download.py [--root /home/user/data] [--topcow N] [--lung]

* TopCoW (zenodo 15692630, TopCoW2024_Data_Release.zip, 10.5 GB): the zip
  is *stored* (no compression), so only the members we need are read with
  HTTP range requests (the zip central directory, then each member).
  zipfile checks the CRC-32 of each member on read. The full-zip md5 published
  by zenodo cannot be checked without downloading all 10.5 GB, so the sha256
  of every extracted member is recorded instead.
* Lung250M-4B (zenodo 10046885): cloudsTr.zip, cloudsTs.zip, corrfieldTr.zip
  are downloaded whole and checked against the md5 published by zenodo.

Downloaded data are treated as untrusted: they are written under
`<root>/<dataset>/` (outside git) and never executed. `.pth` files must be
read with `torch.load(..., weights_only=True)`.

Checksums are written to `results/checksums_<dataset>.json` (committed).
"""
import argparse
import hashlib
import io
import json
import os
import random
import re
import time
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ZENODO = 'https://zenodo.org/api/records/{rec}'
TOPCOW_REC = 15692630
TOPCOW_ZIP = 'TopCoW2024_Data_Release.zip'
LUNG_REC = 10046885
LUNG_ZIPS = ['cloudsTr.zip', 'cloudsTs.zip', 'corrfieldTr.zip']
SEED = 0


def _urlopen(req, retries=6):
    for i in range(retries):
        try:
            return urllib.request.urlopen(req, timeout=120)
        except Exception as e:  # network errors: retry with backoff
            if i == retries - 1:
                raise
            print('  retry', i + 1, repr(e))
            time.sleep(2 ** i)


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests."""

    def __init__(self, url):
        self.url = url
        self.pos = 0
        req = urllib.request.Request(url, headers={'Range': 'bytes=0-0'})
        with _urlopen(req) as r:
            self.size = int(r.headers['Content-Range'].split('/')[-1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        n = len(b)
        if n == 0 or self.pos >= self.size:
            return 0
        end = min(self.pos + n, self.size) - 1
        for i in range(6):
            try:
                req = urllib.request.Request(
                    self.url, headers={'Range': f'bytes={self.pos}-{end}'})
                with _urlopen(req) as r:
                    data = r.read()
                if len(data) != end - self.pos + 1:
                    raise IOError('short read')
                break
            except Exception as e:
                if i == 5:
                    raise
                print('  retry range', repr(e))
                time.sleep(2 ** i)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def record(rec):
    with _urlopen(ZENODO.format(rec=rec)) as r:
        return json.load(r)


def safe_join(root, name):
    out = os.path.normpath(os.path.join(root, name))
    if not out.startswith(os.path.normpath(root) + os.sep):
        raise ValueError(f'unsafe member path: {name}')
    return out


def topcow_cases(names):
    """Patient ids that have both a CTA and an MRA training image."""
    ids = {}
    for n in names:
        m = re.search(r'imagesTr/topcow_(ct|mr)_(\d+)_0000\.nii\.gz$', n)
        if m:
            ids.setdefault(m.group(2), set()).add(m.group(1))
    return sorted(k for k, v in ids.items() if v == {'ct', 'mr'})


def download_topcow(root, ncases):
    meta = record(TOPCOW_REC)
    url = [f for f in meta['files'] if f['key'] == TOPCOW_ZIP][0]
    url_content = url['links']['self']
    odir = os.path.join(root, 'topcow')
    os.makedirs(odir, exist_ok=True)
    zf = zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(url_content),
                                           buffer_size=1 << 22))
    names = zf.namelist()
    paired = topcow_cases(names)
    rng = random.Random(SEED)
    chosen = rng.sample(paired, ncases)
    split = {'tune': chosen[:3], 'test': chosen[3:], 'all_paired': paired}
    base = 'TopCoW2024_Data_Release/'
    members = [base + 'License.txt', base + 'README.txt']
    for cid in chosen:
        for mod in ('ct', 'mr'):
            members += [
                f'{base}imagesTr/topcow_{mod}_{cid}_0000.nii.gz',
                f'{base}cow_seg_labelsTr/topcow_{mod}_{cid}.nii.gz',
                f'{base}roi_loc_labelsTr/topcow_{mod}_{cid}.txt',
                f'{base}antpos_edges_labelsTr/topcow_{mod}_{cid}.yml',
            ]
    sums = {}
    for m in members:
        if m not in names:
            print('missing member', m)
            continue
        out = safe_join(odir, m[len(base):])
        info = zf.getinfo(m)
        if not (os.path.exists(out) and os.path.getsize(out) == info.file_size):
            os.makedirs(os.path.dirname(out), exist_ok=True)
            print('extract', m, info.file_size)
            with zf.open(m) as src, open(out + '.part', 'wb') as dst:
                while True:   # CRC-32 is checked by zipfile at EOF
                    chunk = src.read(1 << 22)
                    if not chunk:
                        break
                    dst.write(chunk)
            os.replace(out + '.part', out)
        sums[m[len(base):]] = dict(sha256=sha256(out), size=info.file_size,
                                   crc32=f'{info.CRC:08x}')
    info = dict(record=TOPCOW_REC, file=TOPCOW_ZIP, zip_md5=url['checksum'],
                zip_size=url['size'], seed=SEED, split=split,
                licence='TopCoW training data: "Open use. Must provide the '
                        'source. Use for commercial purposes requires '
                        'permission of the data owner." (OpenData Swiss); '
                        'see License.txt',
                members=sums)
    with open(os.path.join(odir, 'split.json'), 'w') as f:
        json.dump(split, f, indent=1)
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    with open(os.path.join(HERE, 'results', 'checksums_topcow.json'), 'w') as f:
        json.dump(info, f, indent=1)


def download_lung(root):
    meta = record(LUNG_REC)
    odir = os.path.join(root, 'lung250m4b')
    os.makedirs(odir, exist_ok=True)
    sums = {}
    for fmeta in meta['files']:
        key = fmeta['key']
        if key not in LUNG_ZIPS:
            continue
        out = os.path.join(odir, key)
        want = fmeta['checksum'].split(':')[-1]
        if not (os.path.exists(out) and md5(out) == want):
            print('download', key, fmeta['size'])
            with _urlopen(fmeta['links']['self']) as r, \
                    open(out + '.part', 'wb') as f:
                while True:
                    chunk = r.read(1 << 22)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(out + '.part', out)
        got = md5(out)
        assert got == want, (key, got, want)
        # extract (data only, no __MACOSX resource forks), path-checked
        with zipfile.ZipFile(out) as zf:
            for m in zf.namelist():
                if m.startswith('__MACOSX') or m.endswith('/') or \
                        '.ipynb_checkpoints' in m or m.endswith('.DS_Store'):
                    continue
                dst = safe_join(odir, m)
                if not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with zf.open(m) as s, open(dst, 'wb') as d:
                        d.write(s.read())
        sums[key] = dict(md5=got, sha256=sha256(out), size=fmeta['size'])
    info = dict(record=LUNG_REC, licence=meta['metadata'].get('license'),
                files=sums)
    with open(os.path.join(HERE, 'results', 'checksums_lung250m4b.json'),
              'w') as f:
        json.dump(info, f, indent=1)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/user/data')
    p.add_argument('--topcow', type=int, default=0,
                   help='number of paired TopCoW patients (0: skip)')
    p.add_argument('--lung', action='store_true')
    a = p.parse_args()
    if a.topcow:
        download_topcow(a.root, a.topcow)
    if a.lung:
        download_lung(a.root)
