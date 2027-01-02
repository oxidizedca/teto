# SPDX-License-Identifier: Apache-2.0
"""Merge the two Teto overrides after Droidloom prepares its cell specification."""
import hashlib
import json
import os
from pathlib import Path
import pwd
import stat
import subprocess
import sys
import tempfile

ROOT = Path('/usr/lib/droidloom/teto')
CELL = Path('/etc/droidloom/cell.json')
STATE = Path('/var/lib/droidloom/teto')
BINARY = 'libberberis_arm64.so'
CORE = 'system/lib64/' + BINARY
META = 'system/etc/droidloom-native-bridge.json'
METADATA = Path(META).name
MANAGED = 'teto-standalone-v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, indent=2) + '\n').encode()


def snapshot(path):
    require(path.resolve() == path and not path.is_symlink(), f'Unexpected link: {path}')
    if not path.exists():
        return None
    info = path.stat()
    require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o022,
            f'Unmanaged file: {path}')
    return path.read_bytes(), stat.S_IMODE(info.st_mode)


def read(path):
    item = snapshot(path)
    require(item is not None, f'Missing file: {path}')
    return item[0]


def directory(path):
    require(path.resolve() == path, f'Unexpected directory link: {path}')
    path.mkdir(mode=0o755, exist_ok=True)
    st = path.stat()
    require(stat.S_ISDIR(st.st_mode) and st.st_uid == os.geteuid() and not st.st_mode & 0o022,
            f'Unmanaged directory: {path}')


def publish(path, item):
    if item is None:
        path.unlink(missing_ok=True)
        return
    data, mode = item
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as dest:
            dest.write(data)
            os.fchmod(fd, mode)
            dest.flush()
            os.fsync(fd)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def targets():
    return {'/'+CORE: str(ROOT/BINARY), '/'+META: str(STATE/METADATA)}


def mount_journal(*, check_metadata=True):
    """Only reclaim state created by our hook, including interrupted starts."""
    journal = snapshot(STATE/'prior.json')
    meta = snapshot(STATE/METADATA) if check_metadata else None
    if journal is None:
        require(meta is None, 'Unmanaged bridge metadata')
        return None
    record = json.loads(journal[0])
    require(isinstance(record, dict) and record.get('format') == MANAGED and
            'metadata_override' in record and
            (record['metadata_override'] is None or record['metadata_override']['target'] == '/'+META), 'Unrecognized Teto mount journal')
    require(meta is None or digest(meta[0]) == record['metadata_sha256'],
            'Modified Teto bridge metadata')
    return record


def base_cell():
    """Undo our own entries in memory. A freshly generated spec always wins."""
    cfg = json.loads(read(CELL))
    mounts = cfg.setdefault('android_file_overrides', [])
    ours = targets()
    active = [m for m in mounts if m['target'] in ours and m['source'] == ours[m['target']]]
    if active:
        require(len(active) == 2 and {m['target'] for m in active} == set(ours),
                'Incomplete Teto mount pair')
        previous = mount_journal(check_metadata=False)
        require(previous is not None, 'Missing Teto mount journal')
        for m in active:
            if m['target'] == '/'+META and previous['metadata_override'] is not None:
                mounts[mounts.index(m)] = previous['metadata_override']
            else:
                mounts.remove(m)
    return cfg, bool(active)


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inspect_abi(cfg, manifest, overrides, inputs):
    # Extract and inspect the libraries as the desktop owner. The startup
    # hook has no dependency on the checkout or the original build image.
    helper, tools, libs, core = inputs or (ROOT/'bridge_abi.py', ROOT, ROOT, ROOT/BINARY)
    image = Path(cfg['image_dir'])/'images/system.img'
    uid = int(cfg['host_uid'])
    require(uid > 0, 'Missing desktop owner')
    request = dict(image=str(image), tools=str(tools), libs=str(libs), core=str(core),
                   proxies=manifest['proxy_names'], overrides=overrides)
    result = subprocess.run(['/usr/bin/python3', '-ISB', helper], input=encoded(request),
                            user=uid, group=pwd.getpwuid(uid).pw_gid, extra_groups=[],
                            cwd='/', env={'PATH': '/usr/bin:/bin'}, stdout=subprocess.PIPE,
                            check=True, timeout=45)
    return json.loads(result.stdout)


def merge(cfg, manifest, inputs=None):
    """Rebuild metadata from the current image and effective library overrides."""
    mounts = cfg['android_file_overrides']
    prior = None
    overrides = {}
    for entry in mounts:
        target = entry['target']
        if target == '/'+CORE:
            raise ValueError(f'Conflicting core override: {target}. Remove it before installing Teto.')
        if target == '/'+META:
            require(prior is None and not entry.get('only_with'), f'Conflicting override: {target}')
            prior = entry
        elif target in ('/system/lib64', '/system/etc', '/system/apex'):
            raise ValueError(f'Conflicting directory override: {target}')
        elif (target.startswith('/system/lib64/libberberis_proxy_') or
              target in ('/system/lib64/libandroid.so', '/system/lib64/liblog.so',
                         '/system/lib64/libc++.so', '/system/apex/com.android.runtime.apex')):
            require(not entry.get('only_with') and target[1:] not in overrides,
                    f'Ambiguous ABI override: {target}')
            overrides[target[1:]] = entry['source']

    meta = inspect_abi(cfg, manifest, overrides, inputs)
    if prior:
        overlay = json.loads(read(Path(prior['source'])))
        require((overlay['host_abi'], overlay['guest_abi']) == ('x86_64', 'arm64-v8a'),
                'Wrong guest metadata ABI')
        # The compatibility package owns guest libraries only. Its receipt
        # can predate the current system image and its host proxy binaries.
        meta['files'].update({k: v for k, v in overlay['files'].items()
                              if k.startswith('system/lib64/arm64/')})
    meta['build_source'] = dict(working_tree=True, artifact_sha256=manifest['sha256'])
    meta['files'][CORE] = manifest['sha256']
    for target, source in targets().items():
        entry = dict(source=source, target=target)
        if target == '/'+META and prior:
            mounts[mounts.index(prior)] = entry
        else:
            mounts.append(entry)
    return prior, meta


def detach():
    if not CELL.exists():
        return
    cfg, active = base_cell()
    if active:
        publish(CELL, (encoded(cfg), CELL.stat().st_mode & 0o777))
    if STATE.exists() and mount_journal(check_metadata=False) is not None:
        mount_journal()
        directory(STATE)
        for name in (METADATA, 'prior.json'):
            (STATE/name).unlink(missing_ok=True)


def attach():
    # Handle an interrupted stop before validating the next image. Never leave
    # an incompatible translation core in a regenerated cell specification.
    try:
        detach()
        manifest = json.loads(read(ROOT/'manifest.json'))
        require(manifest['format'] == MANAGED, 'Unknown Teto manifest')
        require(digest(read(ROOT/BINARY)) == manifest['sha256'], 'Teto checksum mismatch')
        cfg, _ = base_cell()
        prior, meta = merge(cfg, manifest)
        mount_journal()
        directory(STATE)
        metadata = encoded(meta)
        journal = dict(format=MANAGED, metadata_override=prior, metadata_sha256=digest(metadata))
        publish(STATE/'prior.json', (encoded(journal), 0o600))
        publish(STATE/METADATA, (metadata, 0o644))
        publish(CELL, (encoded(cfg), CELL.stat().st_mode & 0o777))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        print(f'Teto inactive, using existing Droidloom mounts: {error}', file=sys.stderr)
        return False
    return True


if __name__ == '__main__':
    os.umask(0o022)
    if sys.argv[1:] == ['start']:
        attach()
    elif sys.argv[1:] == ['stop']:
        detach()
    else:
        sys.exit('Expected start or stop')
