"""Check the standalone ELF and its Android 17 proxy ABI before publication."""
from pathlib import Path
import hashlib
import sys
import re
import subprocess

root=Path(__file__).resolve().parents[2]
d=root/'dependencies'
base=root/'dependencies/android-abi'
system=base/'system/lib64'

def require(x,msg):
    if not x:raise ValueError(msg)
def sha(x):
    with x.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(cmd,*args):
    tool=d/'tools/usr/bin'/cmd
    env={'LD_LIBRARY_PATH':str(d/'tools/usr/lib/x86_64-linux-gnu'),'PATH':'/usr/bin:/bin','LC_ALL':'C'}
    return subprocess.check_output([tool,*args],env=env,text=True)
def symbols(f,defined=True):
    return {x.split()[-1].split('@')[0] for x in run('llvm-nm-22','-D','--defined-only' if defined else '--undefined-only',f).splitlines() if x.strip()}
def needed(f):
    return re.findall(r'\(NEEDED\).*?\[([^\]]+)\]',run('llvm-readelf-22','-d',f))
def dep(f):
    return set(needed(f))
def validate(f,machine):
    data=f.read_bytes()
    require(data[:6]==b'\x7fELF\x02\x01' and data[16:18]==b'\x03\x00' and int.from_bytes(data[18:20],'little')==machine,str(f))
    headers=run('llvm-readelf-22','-W','-l',f)
    require('RWE' not in headers and 'GNU_RELRO' in headers and 'GNU_STACK' in headers,str(f))
    loads=[x for x in headers.splitlines() if x.strip().startswith('LOAD ')]
    require(loads and all(int(l.split()[-1],0)>=16384 for l in loads),str(f))
    dynamic=run('llvm-readelf-22','-W','-d',f)
    require(f'Library soname: [{f.name}]' in dynamic and not any(x in dynamic for x in ('TEXTREL','RUNPATH','RPATH')),str(f))

def check_imports(f, libs, *, aliases=None):
    providers=set()
    for name in dep(f):
        if aliases:
            name=aliases.get(name,name)
        lib=next(path/name for path in libs if (path/name).is_file())
        providers.update(symbols(lib))
    missing=symbols(f,False)-providers
    strong=set()
    for line in run('llvm-nm-22','-D','--undefined-only',f).splitlines():
        tokens=line.split()
        if tokens and tokens[0]=='U':strong.add(tokens[-1].split('@')[0])
    require(not missing & strong,'unresolved '+str(missing & strong))
    print(f.name,sha(f),'dependencies',len(dep(f)),'exports',len(symbols(f)),'unresolved_strong',len(missing & strong))


core=Path(sys.argv[1])
original=system/'libberberis_arm64.so'
expected={'liblog.so','libdl_android.so','libc++.so','libc.so','libm.so','libdl.so'}
validate(core,62)
require(dep(core)==dep(original)==expected|{'libandroid.so'},'Unexpected core dependencies')
require('NativeBridgeItf' in symbols(core),'NativeBridgeItf')
required=set()
legacy=symbols(original)
proxies=sorted(system.glob("libberberis_proxy_*.so"))
for file in proxies:
    required.update(symbols(file,False)&legacy)
require(len(proxies)==21 and len(required)==28 and not required-symbols(core),'proxy exports '+str(required-symbols(core)))
require(b'DigitalisHeavy\x00' in core.read_bytes(),'missing worker')
check_imports(core, [base/'apex/com.android.runtime/lib64/bionic',system])
print('ABI_OK', len(proxies), 'proxy libraries,', len(required), 'required symbols')
