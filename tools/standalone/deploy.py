# SPDX-License-Identifier: Apache-2.0
"""Install the standalone Teto component for a configured Droidloom cell."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import pwd
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'out'
TOOLS = HERE.parents[1] / 'dependencies/tools/usr'
sys.path.insert(0, str(HERE))
import mounts as m
from mounts import MANAGED, digest, encoded, publish, require, snapshot

DROPIN = Path('/etc/systemd/system/droidloomd.service.d/90-teto.conf')
BACKUPS = Path('/var/backups/droidloom/teto')


def outputs(folder):
    hashes = folder/'SHA256SUMS'
    require(hashes.is_file() and not hashes.is_symlink(), 'Invalid build manifest')
    path = folder/m.BINARY
    require(path.is_file() and not path.is_symlink(), f'Invalid build output: {path}')
    data = path.read_bytes()
    require(hashes.read_bytes() == f'{digest(data)}  {m.BINARY}\n'.encode(),
            'Build checksum mismatch. Run ./build.sh again.')
    return data


def plan(core):
    m.mount_journal()
    manifest = m.ROOT/'manifest.json'
    helper = m.ROOT/'bridge_abi.py'
    extractor = m.ROOT/'fsck.erofs'
    library = m.ROOT/'libdeflate.so.0'
    basic = (m.ROOT/m.BINARY, m.ROOT/'mounts.py', DROPIN)
    paths = (*basic, helper, extractor, library)
    current = {path: snapshot(path) for path in (*paths, manifest)}
    if any(current.values()):
        require(all(current[p] for p in (*basic, manifest)), 'Incomplete or foreign Teto installation')
        receipt = json.loads(current[manifest][0])
        owned = receipt['files']
        require(receipt.get('format') == MANAGED and
                set(owned) == {p.name for p in paths if current[p]} and
                all(digest(current[p][0]) == owned[p.name] for p in paths if current[p]),
                'Unrecognized or modified Teto installation')
    if core is None:
        return dict.fromkeys(current)

    from prepare import sums
    libs = TOOLS/'lib/x86_64-linux-gnu'
    proxies = sorted(k for k in sums('android-abi') if k.startswith('system/lib64/libberberis_proxy_'))
    require(proxies, 'Missing proxy ABI inputs')
    receipt = dict(format=MANAGED, sha256=digest(core), proxy_names=proxies)
    cfg, _ = m.base_cell()
    m.merge(cfg, receipt, (HERE/helper.name, TOOLS/'bin', libs, OUT/m.BINARY))
    files = {basic[0]: (core, 0o755), basic[1]: ((HERE/'mounts.py').read_bytes(), 0o644),
             DROPIN: ((HERE/DROPIN.name).read_bytes(), 0o644),
             helper: ((HERE/helper.name).read_bytes(), 0o644),
             extractor: ((TOOLS/'bin'/extractor.name).read_bytes(), 0o755),
             library: ((libs/library.name).read_bytes(), 0o644)}
    receipt['files'] = {p.name: digest(data) for p, (data, _) in files.items()}
    files[manifest] = (encoded(receipt), 0o644)
    return files


def command(*args, desktop=False):
    options = {}
    if desktop:
        uid = json.loads(m.read(m.CELL))['host_uid']
        owner = pwd.getpwuid(uid)
        runtime = f'/run/user/{uid}'
        env = dict(HOME=owner.pw_dir, USER=owner.pw_name, PATH='/usr/local/bin:/usr/bin:/bin',
                   XDG_RUNTIME_DIR=runtime, DBUS_SESSION_BUS_ADDRESS='unix:path=' + runtime + '/bus')
        options.update(user=uid, group=owner.pw_gid, cwd=owner.pw_dir, env=env,
                       extra_groups=os.getgrouplist(owner.pw_name, owner.pw_gid))
    return subprocess.check_output(args, text=True, timeout=260, **options).strip()


class Session:
    def __init__(self):
        self.units = []
        self.ctl = shutil.which('droidloomctl', path='/usr/local/bin:/usr/bin')
        uid = json.loads(m.read(m.CELL))['host_uid']
        for desktop, name in ((True, 'droidloom.service'), (False, 'droidloomd.service')):
            if desktop and not Path(f'/run/user/{uid}/bus').is_socket():
                continue
            cmd = ['/usr/bin/systemctl'] + (['--user'] if desktop else [])
            state = command(*cmd, 'show', '--value', '-p', 'ActiveState', name, desktop=desktop)
            require(state in ('active', 'inactive'), f'{name} is {state}')
            if state == 'active':
                self.units.append((desktop, cmd, name))
        require(not self.units or not self.units[-1][0], 'Android desktop has no system daemon')
        self.running = len(self.units) == 2
        if self.units:
            require(self.ctl, 'Missing droidloomctl')
            if not self.running:
                status = json.loads(command(self.ctl, 'status', '--cell', '--json', desktop=True))
                require(status.get('state') != 'running',
                        'Stop the manually started Android cell before deployment')

    def stop(self):
        for desktop, cmd, name in self.units:
            command(*cmd, 'stop', name, desktop=desktop)

    def start(self):
        for desktop, cmd, name in reversed(self.units):
            command(*cmd, 'start', name, desktop=desktop)

    def verify(self, installed):
        if self.units:
            _, active = m.base_cell()
            require(active == installed, 'Unexpected Teto overrides after daemon startup')
        if not self.running:
            print('Android mount verification deferred until the cell starts')
            return
        result = json.loads(command(self.ctl, 'wait', '--cell', '--json', desktop=True))
        require(result.get('ok') and result.get('state') == 'running', 'Android failed to start')
        proc = Path('/proc')/str(int(result['host_pid']))
        # The launcher may be the namespace owner or its unshare parent.
        children = (proc/'task'/proc.name/'children').read_text().split()
        for process in [proc, *(Path('/proc')/pid for pid in children)]:
            guest = process/'root'
            if (guest/m.CORE).is_file() and (guest/m.META).is_file():
                break
        else:
            raise ValueError('Android bridge files are missing')
        bindings = {item['target']: item['source']
                    for item in json.loads(m.read(m.CELL)).get('android_file_overrides', [])}
        for target in m.targets():
            if target in bindings:
                require((guest/target[1:]).samefile(bindings[target]), f'Android mount mismatch: {target}')
        meta = json.loads((guest/m.META).read_bytes())
        require(meta['files'][m.CORE] == m.file_hash(guest/m.CORE), 'Android core metadata mismatch')
        print('ANDROID_OK')


def differences(files):
    return {p: (before, after) for p, after in files.items() if (before := snapshot(p)) != after}


def reload_units():
    command('/usr/bin/systemctl', 'daemon-reload')


def apply(session, changes, installed=True):
    if not changes:
        if installed:
            session.verify(True)
        return
    BACKUPS.mkdir(parents=True, exist_ok=True, mode=0o700)
    backup = Path(tempfile.mkdtemp(prefix='before-', dir=BACKUPS))
    print('BACKUP', backup)
    for path, (old, _) in changes.items():
        if old is not None:
            publish(backup/path.name, old)
    (backup/'changes.json').write_bytes(encoded({str(p): p.name if old else None
                                                 for p, (old, _) in changes.items()}))
    applied = []
    try:
        session.stop()
        # The drop-in normally performs this on stop. Recover a stale pair
        # left by an interrupted boot even when the daemon is already idle.
        m.detach()
        if installed:
            m.directory(m.ROOT)
            m.directory(DROPIN.parent)
        for path, (before, after) in changes.items():
            require(snapshot(path) == before, f'File changed during deployment: {path}')
            publish(path, after)
            applied.append(path)
            require(snapshot(path) == after, f'Installation mismatch: {path}')
        reload_units()
        session.start()
        session.verify(installed)
    except BaseException:
        if applied:
            session.stop()
            m.detach()
            for path in reversed(applied):
                publish(path, changes[path][0])
            reload_units()
            print('ROLLED_BACK', backup)
        session.start()
        raise
    if not installed:
        for folder in (m.ROOT, m.STATE):
            if folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()


@contextmanager
def deployment_lock():
    fd = os.open(m.ROOT.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def main(mode):
    os.umask(0o022)
    require(mode in ('--check', '--apply', '--uninstall') and os.geteuid() == 0, 'Use ./deploy.sh')
    with deployment_lock():
        cfg = json.loads(m.read(m.CELL))
        uid = cfg['host_uid']
        require(uid > 0 and int(os.environ.get('SUDO_UID', uid)) in (0, uid),
                'Run as the installed desktop owner')
        installed = mode != '--uninstall'
        changes = differences(plan(outputs(OUT) if installed else None))
        session = Session()
        print('CHANGES', *(changes or ['none']))
        if mode == '--check':
            if not changes:
                session.verify(True)
            print('CHECK_OK')
        else:
            apply(session, changes, installed)
            print('DEPLOY_OK' if installed else 'UNINSTALL_OK')


if __name__ == '__main__':
    try:
        main(*sys.argv[1:])
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as err:
        sys.exit(f'deploy: {err}')
