"""Prepare pinned host tools, AOSP headers and Android 17 link inputs locally."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from aosp import content_digest, unpack

HERE = Path(__file__).resolve().parent
DEPS = HERE.parents[1] / 'dependencies'
CACHE = DEPS / 'cache'
MIRRORS = ('https://archive.ubuntu.com/ubuntu/', 'https://mirrors.ustc.edu.cn/ubuntu/',
           'https://snapshot.ubuntu.com/ubuntu/20261217T000000Z/',
           'https://snapshot.ubuntu.com/ubuntu/20261201T000000Z/')
PACKAGE = 'droidloom-image_0.1.0-75_amd64.deb'
PACKAGE_SHA = 'd1bcf707f093c5a41f7cc9c800768d64e259a2411ef6ad9673ba06ae55f82a8a'
IMAGE = Path('usr/lib/droidloom/images/images/system.img')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def sums(name):
    return {path: digest for digest, path in
            (line.split() for line in (HERE / (name + '.sha256')).read_text().splitlines())}


def tree_digest(top):
    digest = hashlib.sha256()
    for p in sorted(top.rglob('*')):
        if p.is_symlink():
            value = 'link ' + os.readlink(p)
        elif p.is_file():
            value = ('x ' if p.stat().st_mode & 0o111 else 'f ') + sha(p)
        else:
            continue
        digest.update(f'{value}  {p.relative_to(top)}\n'.encode())
    return digest.hexdigest()


def fetch(path, digest, urls, offline, content=None):
    def verify(f):
        if sha(f) != digest and (content is None or content_digest(f) != content):
            raise ValueError(f'Checksum mismatch: {path}')
    if path.is_file():
        verify(path)
        return path
    if offline:
        raise FileNotFoundError(f'Offline cache miss: {path}')
    path.parent.mkdir(exist_ok=True, parents=True)
    print('GET', path.name, flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / 'download'
        for url in urls:
            try:
                subprocess.run(['curl', '-q', '-fsSL', '--proto', '=https', '--proto-redir', '=https',
                                '--retry', '2', '--connect-timeout', '15', '--speed-time', '90',
                                '--speed-limit', '512', '-o', part, url], check=True)
                verify(part)
                part.replace(path)
                return path
            except (subprocess.CalledProcessError, ValueError) as err:
                print(err, flush=True)
    raise RuntimeError(f'No verified download for {path.name}')


def packages(name, dest, offline):
    def get(item):
        rel, digest = item
        return fetch(CACHE/'debs'/Path(rel).name, digest, [url+rel for url in MIRRORS], offline)
    with ThreadPoolExecutor(4) as pool:
        for deb in pool.map(get, sums(name).items()):
            subprocess.run(['dpkg-deb', '-x', deb, dest], check=True)
    if name == 'sysroot':
        # The generator runs on Linux. Resolve glibc linker scripts inside the sysroot.
        for folder in ('lib', 'lib64'):
            (dest/folder).symlink_to('usr/'+folder)
        (dest/'usr/lib64').mkdir(exist_ok=True)
        (dest/'usr/lib64/ld-linux-x86-64.so.2').symlink_to('/lib64/ld-linux-x86-64.so.2')
        libs = Path('usr/lib/x86_64-linux-gnu')
        for lib in ('libc.so.6', 'libm.so.6', 'libmvec.so.1', 'libgcc_s.so.1', 'libpthread.so.0', 'libdl.so.2'):
            (dest/libs/lib).symlink_to(Path('/')/libs/lib)


def android_sources(dest, offline):
    sources = json.loads((HERE/'aosp-sources.json').read_text())
    pins = sums('aosp-content')
    if set(pins) != {entry[2] for entry in sources.values()}:
        raise ValueError('AOSP archive list and pins disagree')

    def get(entry):
        url, digest, name = entry
        return fetch(CACHE/'sources'/name, digest, [url], offline, pins[name])
    with ThreadPoolExecutor(4) as pool:
        for part, archive in zip(sources, pool.map(get, sources.values()), strict=True):
            if not (dest/part).resolve().is_relative_to(dest):
                raise ValueError(part)
            unpack(archive, dest/part, dest)


def extract_abi(image, dest, work):
    tools = DEPS/'tools/usr'
    def pick(name, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([tools/'bin/fsck.erofs', '--path=/'+name, '--extract='+str(target),
                        '--no-preserve', image], check=True, stdout=subprocess.DEVNULL,
                       env=dict(os.environ, LD_LIBRARY_PATH=str(tools/'lib/x86_64-linux-gnu')))
    apex = work/'runtime.apex'
    pick('system/apex/com.android.runtime.apex', apex)
    with zipfile.ZipFile(apex) as z:
        z.extract('apex_payload.img', work)
    for name in sums('android-abi'):
        if name.startswith('apex/'):
            rel = name.split('/', 2)[2]
            subprocess.run(['debugfs', '-R', 'dump /'+rel+' result', 'apex_payload.img'],
                           check=True, cwd=work, stderr=subprocess.PIPE)
            (dest/name).parent.mkdir(parents=True, exist_ok=True)
            (work/'result').rename(dest/name)
        else:
            pick(name, dest/name)


def android_abi(dest, work, args):
    if args.abi_from:
        for name in sums('android-abi'):
            (dest/name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.abi_from/name, dest/name)
    else:
        image = args.image
        if image is None:
            package = fetch(CACHE/PACKAGE, PACKAGE_SHA,
                            ['https://github.com/denialwm/droidloom/releases/download/packages/'+PACKAGE],
                            args.offline)
            subprocess.run(['dpkg-deb', '-x', package, work], check=True)
            image = work/IMAGE
        extract_abi(image, dest, work)
    for name, expected in sums('android-abi').items():
        if sha(dest/name) != expected:
            raise ValueError('Unexpected Android ABI file: '+name)
        # Only read these libraries. EROFS and a copied SDK can have different execute bits.
        (dest/name).chmod(0o644)


def prepare(name, args):
    dest = DEPS/name
    record = DEPS/(name+'.json')
    locks = {'aosp17': ['aosp-sources.json', 'aosp-content.sha256']}.get(name, [name+'.sha256'])
    inputs = {f: sha(HERE/f) for f in locks}
    if dest.exists():
        current = {'inputs': inputs, 'tree': tree_digest(dest)}
        if not record.is_file() or json.loads(record.read_text()) != current:
            raise ValueError(f'Changed dependency or lock. Move {dest} aside and prepare again.')
    else:
        if args.check:
            raise FileNotFoundError(dest)
        with tempfile.TemporaryDirectory(dir=DEPS) as tmp:
            work = Path(tmp)
            tree = work/name
            tree.mkdir()
            if name == 'aosp17':
                android_sources(tree, args.offline)
            elif name == 'android-abi':
                android_abi(tree, work, args)
            else:
                packages(name, tree, args.offline)
            stamp = work/'record'
            stamp.write_text(json.dumps({'inputs': inputs, 'tree': tree_digest(tree)}, indent=2)+'\n')
            stamp.replace(record)
            tree.rename(dest)
    print('VERIFIED', name, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, prog="./build.sh", allow_abbrev=False)
    parser.add_argument('--offline', action='store_true', help='only use local inputs and cached downloads')
    parser.add_argument('--check', action='store_true', help='verify prepared dependencies only')
    parser.add_argument('--prepare', action='store_true', help='prepare dependencies without compiling')
    abi = parser.add_mutually_exclusive_group()
    abi.add_argument('--image', type=Path, help='import Android ABI from a local system.img')
    abi.add_argument('--abi-from', type=Path, help='import an extracted Android ABI directory')
    args = parser.parse_args()
    DEPS.mkdir(exist_ok=True)
    for name in ('tools', 'sysroot', 'android-abi', 'aosp17'):
        prepare(name, args)
