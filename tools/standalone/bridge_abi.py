# SPDX-License-Identifier: Apache-2.0
"""Inspect the effective Android bridge ABI without loading Android code."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile

SYSTEM = 'system/lib64/'
APEX = 'system/apex/com.android.runtime.apex'
PROXY = SYSTEM + 'libberberis_proxy_'
CORE = SYSTEM + 'libberberis_arm64.so'
META = 'system/etc/droidloom-native-bridge.json'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def run(*args, **options):
    env = dict(PATH='/usr/bin:/usr/sbin:/bin', LC_ALL='C')
    env.update(options.pop('env', {}))
    return subprocess.run(args, env=env, check=True, timeout=15, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, **options).stdout


class Library:
    """Keep versioned symbols distinct. Default versions also satisfy bare imports."""
    def __init__(self, path, soname):
        data = path.read_bytes()
        require(data[:6] == b'\x7fELF\x02\x01' and data[16:20] == b'\x03\0\x3e\0',
                f'{soname}: expected x86_64 shared library')
        info = run('/usr/bin/readelf', '-W', '-l', '-d', '-V', '--dyn-syms', path)
        require(re.findall(r'\(SONAME\).*?\[(.*?)\]', info) == [soname], f'Wrong SONAME: {soname}')
        self.needed = set(re.findall(r'\(NEEDED\).*?\[(.*?)\]', info))
        # LIBC, for example, is a version name shared by several SONAMEs.
        versions = {}
        provider = None
        for line in info.splitlines():
            if match := re.search(r'File: (\S+) +Cnt:', line):
                provider = match[1]
            elif provider and (match := re.search(r'Name: .* Flags: .* Version: (\d+)', line)):
                versions[match[1]] = provider
        self.imports = {}
        self.exports = {}
        self.bridge = None
        segments = []
        for line in info.splitlines():
            fields = line.replace('<OS specific>: 10', 'IFUNC').split()
            if fields and fields[0] == 'LOAD':
                segments.append(tuple(int(fields[i], 16) for i in (1, 2, 4)))
            if len(fields) < 8 or not fields[0].endswith(':') or fields[4] not in ('GLOBAL', 'WEAK'):
                continue
            _, value, size, kind, binding, visibility, index, name = fields[:8]
            if kind == 'IFUNC':
                kind = 'FUNC'
            if index == 'UND':
                if binding != 'WEAK':
                    owner = versions[fields[8].strip('()')] if '@' in name else None
                    self.imports[name] = (owner, kind)
                continue
            if visibility not in ('DEFAULT', 'PROTECTED'):
                continue
            self.exports[name.replace('@@', '@')] = kind
            if '@@' in name:
                self.exports[name.split('@')[0]] = kind
            if name.split('@')[0] == 'NativeBridgeItf' and kind == 'OBJECT':
                addr = int(value, 16)
                for offset, start, length in segments:
                    if start <= addr and addr + 4 <= start + length:
                        pos = offset + addr - start
                        self.bridge = (int(size, 0), int.from_bytes(data[pos:pos+4], 'little'))


def check_symbols(core, stock, providers, proxies):
    require(core.bridge and core.bridge[1] and core.bridge == stock.bridge,
            f'NativeBridgeItf size/version mismatch: {core.bridge} vs {stock.bridge}')
    for symbol, (owner, kind) in core.imports.items():
        require(any((not owner or owner == name) and symbol in lib.exports and
                    kind in ('NOTYPE', lib.exports[symbol]) for name, lib in providers.items()),
                f'Unresolved core import: {symbol} from {owner or "direct dependencies"}')
    required = set()
    for name, proxy in proxies.items():
        require(Path(CORE).name in proxy.needed, f'{name}: missing core dependency')
        for symbol, (owner, kind) in proxy.imports.items():
            if owner == Path(CORE).name or symbol in stock.exports or '8berberis' in symbol:
                required.add(symbol)
                require(symbol in core.exports and kind in ('NOTYPE', core.exports[symbol]) and
                        stock.exports.get(symbol, core.exports[symbol]) == core.exports[symbol],
                        f'{name}: incompatible core export {symbol}')
    require(required, 'No translator imports found in Android proxies')
    return len(required)


def inspect(request, work):
    image = Path(request['image'])
    tools = Path(request['tools'])
    overrides = request['overrides']
    def extract(name):
        if name in overrides:
            return Path(overrides[name])
        target = work/Path(name).name
        run(tools/'fsck.erofs', '--path=/'+name, '--no-preserve', '--extract='+str(target),
            image, env={'LD_LIBRARY_PATH': request['libs']})
        return target

    base = json.loads(extract(META).read_bytes())
    require((base['host_abi'], base['guest_abi']) == ('x86_64', 'arm64-v8a'), 'Wrong bridge ABI')
    paths = {n for n in (*base['files'], *overrides) if n.startswith(PROXY)}
    missing = set(request['proxies']) - paths
    require(not missing, f'Missing Android proxies: {sorted(missing)}')
    require(all(re.fullmatch(r'system/lib64/libberberis_proxy_[A-Za-z0-9_.+-]+\.so', n)
                for n in paths), 'Invalid proxy filename')
    core = Library(Path(request['core']), Path(CORE).name)
    stock = Library(extract(CORE), Path(CORE).name)
    with zipfile.ZipFile(extract(APEX)) as archive:
        archive.extract('apex_payload.img', work)
    providers = {}
    for name in sorted(core.needed):
        require(re.fullmatch(r'lib[A-Za-z0-9_.+-]+\.so', name), f'Invalid library name: {name}')
        if name in ('libc.so', 'libm.so', 'libdl.so', 'libdl_android.so'):
            path = work/name
            run('/usr/sbin/debugfs', '-R', 'dump /lib64/bionic/'+name+' '+name,
                'apex_payload.img', cwd=work)
        else:
            path = extract(SYSTEM+name)
        providers[name] = Library(path, name)
    proxies = {}
    for name in sorted(paths):
        path = extract(name)
        proxies[name] = Library(path, Path(name).name)
        base['files'][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    count = check_symbols(core, stock, providers, proxies)
    print(f'ANDROID_ABI_OK {len(proxies)} proxies, {count} strong imports, '
          f'{len(providers)} dependencies, NativeBridgeItf v{core.bridge[1]}', file=sys.stderr)
    return base


if __name__ == '__main__':
    try:
        with tempfile.TemporaryDirectory() as tmp:
            print(json.dumps(inspect(json.load(sys.stdin), Path(tmp))))
    except (ValueError, KeyError, IndexError, TypeError, OSError, subprocess.SubprocessError,
            zipfile.BadZipFile) as error:
        sys.exit(f'Android ABI check failed: {error}')
