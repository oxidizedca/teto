"""Read the local Teto cc_library sources and its common generator inputs."""
import json, os, re, shlex, subprocess, sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
t=root
b=root/"out/build"
modules={}
def parse(bp):
    mod=re.compile(r"^(\w+)\s*\{(.*?)^}",re.M|re.S)
    clean=re.sub(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/',lambda m:m[0] if m[0][0]=='"' else '',bp.read_text(),flags=re.S)
    for match in mod.finditer(clean):
        kind,body=match.groups()
        ident=re.search(r'^\s*name:\s*"([^"]+)"',body,re.M)
        if not ident:continue
        name=ident[1]
        raw=re.sub(r'"(?:\\.|[^"\\])*"|\b[\w.-]+\s*:',lambda m:m[0] if m[0][0]=='"' else '"'+m[0][:-1].strip()+'":',body)
        raw=re.sub(r',\s*([\]}])',r'\1',raw.strip().rstrip(','))
        try:info=json.loads('{'+raw+'}')
        except Exception as err:
            if 'test' not in name and not 'riscv' in name:print("Skipped",bp.relative_to(t),name,str(err),file=sys.stderr)
            continue
        modules[name]=(kind,bp.parent,info)
# AOSP dependencies have their own unrelated Blueprint modules.
parse(t/"Android.bp")
for folder in sorted(t.iterdir()):
    if folder.is_dir() and folder.name not in (".git", "dependencies", "out"):
        for bp in sorted(folder.rglob("Android.bp")):
            parse(bp)
def attrs(d):
    yield d
    for a in [d.get("arch",{}).get("x86_64"),d.get('target',{}).get('bionic'),d.get('target',{}).get('android'),d.get('target',{}).get('android_x86_64'),d.get('soong_config_variables',{}).get("translation_arch",{}).get("arm64_to_x86_64")]:
        if a:yield from attrs(a)
def get(name,prop):
    kind,folder,m=modules[name]
    for x in attrs(m):
        for parent in x.get('defaults',[]):
            if parent in modules:yield from get(parent,prop)
            elif parent.startswith(('berberis','libberberis')):raise KeyError(parent)
        if prop in x:
            for item in x[prop] if isinstance(x[prop],list) else [x[prop]]:
                if prop in ('srcs','local_include_dirs','export_include_dirs','exclude_srcs') and not item.startswith(':'):
                    yield folder/item
                else:yield item
def vals(name,prop):return list(dict.fromkeys(get(name,prop)))
def group(name):
    out=[]
    for s in vals(name,'srcs'):
        if isinstance(s,str) and s.startswith(':'):
            if modules[s[1:]][0]=='filegroup':out+=group(s[1:])
            else:out.append(s)
        elif '*' in str(s):out+=sorted(s.parent.glob(s.name))
        else:out.append(s)
    return out
def components(top):
    seen=set();todo=[top]
    while todo:
        name=todo.pop(0)
        if name in seen:continue
        seen.add(name)
        if name not in modules:
            if name.startswith(('libberberis','berberis')):raise KeyError(name)
            continue
        yield name
        for prop in ('whole_static_libs','static_libs'):
            todo.extend(vals(name,prop))
if __name__=='__main__':
 for name in components('libberberis_arm64'):
    print(name,' '.join(str(s) for s in vals(name,'cflags') if 'NATIVE' in s or not s.startswith(('-W','-DBERBERIS_GUEST_LP64'))),len(group(name)))
 for name,(kind,path,m) in modules.items():
    if kind=='genrule' and 'test' not in name and any(k in name for k in ('x86_64','arm64','jni','common')) and 'riscv' not in name:
        print('gen:',name,vals(name,'cmd')[0][:58])
