from blueprint import *
out=b/"teto"
gen=out/"generated"
aosp=root/'dependencies/aosp17'
items=sys.argv[1:]
idx=items.index('--link')
flags=items[:idx];ldflags=items[idx+1:]
includes=[gen]+[t/part/'include' for part in [
    'guest_state/arm64','guest_abi/arm64','heavy_optimizer/arm64','guest_os_primitives/arm64','code_gen_lib/arm64_to_all',
    'intrinsics/arm64_to_all','intrinsics/all_to_x86_32_or_x86_64','intrinsics/all_to_x86_64','intrinsics/riscv64_to_x86_64','intrinsics/riscv64_to_all','android_api/digitalis_extra_proxy']]
includes+=sorted(t.glob('*/include'))
includes += [aosp/part for part in ['frameworks/libs/native_bridge_support/guest_state_accessor/include',
   'frameworks/libs/native_bridge_support/guest_state/include','frameworks/libs/native_bridge_support/android_api/linker/include',
   'frameworks/libs/native_bridge_support/android_api/vdso/include',
   'frameworks/native/include','frameworks/native/libs/nativewindow/include','frameworks/native/libs/arect/include',
   'frameworks/native/opengl/include','frameworks/native/vulkan/include','system/libziparchive/include','system/libprocinfo/include',
   'system/core/libutils/include','system/core/libutils/binder/include','system/core/libsystem/include','system/core/libcutils/include',
   'external/zlib','external/abseil-cpp']]
includes+=[t/'runtime_primitives',t/'guest_os_primitives',t/'native_bridge',t/'jni',t/'kernel_api',t/'intrinsics',t/'guest_loader']
extra=['-DBERBERIS_GUEST_LP64=1','-fno-omit-frame-pointer','-Wno-unused-command-line-argument','-Wno-missing-designated-field-initializers',
       '-ffp-contract=off','-fno-math-errno','-fno-trapping-math','-fno-common']
def quote(seq):return shlex.join([str(s) for s in seq]).replace('$','$$')
lines=['ninja_required_version = 1.10',
       'common = '+quote(flags+extra),
       'includes = '+quote(['-I'+str(x) for x in includes if x.is_dir()]),
       'rule cxx','  command = clang++-22 $common $module $includes -MD -MF $out.d -c $in -o $out',
       '  depfile = $out.d','  deps = gcc','  description = CXX $out',
       'rule link','  command = clang++-22 '+quote(ldflags)+
       ' -shared -Wl,-soname,libberberis_arm64.so -o $out '+quote([b/'x86_64/crtbegin_so.o'])+
       ' $in -Wl,--no-as-needed -llog -landroid -ldl_android -lc++ -lc -lm -ldl '+
       quote([aosp/'prebuilts/clang/host/linux-x86/clang-r584948b/lib/clang/22/lib/linux/libclang_rt.builtins-x86_64-android.a'])+
       ' '+quote([b/'x86_64/crtend_so.o']),'  description = LINK $out']
srcs=[]
for name in components("libberberis_arm64"):
    module=['-I'+str(x) for x in vals(name,'local_include_dirs')]
    module+=['-I'+str(modules[name][1])]
    module+=[x for x in vals(name,'cflags') if not x.startswith('-W') and x not in extra]
    if name=='libberberis_intrinsics_arm64':module.append('-I'+str(t/'intrinsics/arm64_to_all/include'))
    for path in group(name):
        assert path.is_file(),path
        obj='obj/'+name+'/'+str(path.relative_to(t))+'.o'
        lines+=['build '+obj+': cxx '+str(path).replace('$','$$').replace(' ', '$ ').replace(':','$:'),'  module = '+quote(module)]
        srcs.append(obj)
lines+=['build libberberis_arm64.so: link '+' '.join(srcs)+' libteto_support.a','default libberberis_arm64.so']
(out/'build.ninja').write_text('\n'.join(lines)+'\n')
print('SOURCES',len(srcs),flush=True)
