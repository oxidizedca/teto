from blueprint import *
gen=b/'teto/generated'
gen.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join(str(t/a) for a in ('assembler','backend','intrinsics','device_arch_info','jni')))
for name,(kind,path,m) in modules.items():
 if kind!='genrule' or not name.startswith('libberberis_'):continue
 if any(k in name for k in ['test','_x86_32','vulkan','inline_headers','backend_machine_ir_gen_headers_riscv','using_riscv','gen_public_headers_riscv32','using_x86_32','_headers_riscv32']):continue
 if name.endswith('riscv64') or 'riscv64_to_arm' in name:continue
 tool,=vals(name,'tools')
 folder=modules[tool][1]
 script=folder/modules[tool][2]['main']
 out=[gen/x for x in vals(name,'out')]
 inputs=group(name)
 for dst in out:dst.parent.mkdir(exist_ok=True,parents=True)
 args=[sys.executable,'-B',str(script)]
 for token in vals(name,'cmd')[0].split(') ',1)[1].split():
    if token=='$(in)':args+=list(map(str,inputs))
    elif token=='$(out)':args+=list(map(str,out))
    else:args.append(token)
 print('GENERATE',name,len(out),flush=True)
 subprocess.run(args,cwd=t,env=env,check=True)
 assert all(q.exists() for q in out)
