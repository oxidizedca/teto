set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
deps=$root/dependencies
tree=$root
b=$root/out/build
src=$deps/aosp17
image=$root/dependencies/android-abi
lib=$image/system/lib64
clang=$src/prebuilts/clang/host/linux-x86/clang-r584948b
export PATH="$deps/tools/usr/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$deps/tools/usr/lib/x86_64-linux-gnu"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
arch_env(){
    arch=$1
    case $arch in
        x86_64) cpu=x86; arch_opts=(-march=x86-64 -msse4.2 -mpopcnt); syslib=("$image/apex/com.android.runtime/lib64/bionic" "$lib") ;;
        *) return 2 ;;
    esac
    obj=$b/$arch
    mkdir -p "$obj"
    target=(--target="$arch-linux-android37" "${arch_opts[@]}" -resource-dir "$(clang-22 -print-resource-dir)")
    cflags=("${target[@]}" -fPIC -O2 -DNDEBUG -DANDROID -D_FORTIFY_SOURCE=2 -fstack-protector-strong -ffunction-sections -fdata-sections -nostdlibinc -fno-strict-aliasing)
    # Record paths relative to this checkout in diagnostics and debug info.
    cflags+=(-ffile-prefix-map="$root"=.)
    cinc=(-isystem "$src/bionic/libc/include" -isystem "$src/bionic/libc/kernel/uapi/asm-$cpu"
          -isystem "$src/bionic/libc/kernel/uapi" -isystem "$src/bionic/libc/kernel/android/scsi" -isystem "$src/bionic/libc/kernel/android/uapi"
          -I "$src/bionic/libc/platform" -I "$src/bionic/libc/async_safe/include" -I "$src/bionic/libc")
    cxx=("${cflags[@]}" -std=gnu++20 -fno-exceptions -fno-rtti -fvisibility-inlines-hidden -nostdinc++
          -isystem "$clang/android_libc++/platform/$arch/include/c++/v1" -isystem "$clang/include/c++/v1"
          "${cinc[@]}" -I "$src/art/libnativebridge/include" -I "$src/art/libnativeloader/include"
          -I "$src/libnativehelper/include_jni" -I "$src/libnativehelper/include" -I "$src/libnativehelper/include_platform"
          -I "$src/libnativehelper/header_only_include" -I "$src/system/libbase/include" -I "$src/system/logging/liblog/include"
          -I "$src/external/fmtlib/include")
    ld=("${target[@]}" -nostdlib -fuse-ld=lld --ld-path="$deps/tools/usr/bin/ld.lld-22" -Wl,--build-id=sha1,--no-undefined,--gc-sections,-z,relro,-z,now,-z,noexecstack,-z,max-page-size=16384 -Wl,--hash-style=both)
    for dir in "${syslib[@]}";do ld+=(-L"$dir");done
    builtins=$clang/lib/clang/22/lib/linux/libclang_rt.builtins-$arch-android.a
}
crt(){
    local d="$src/bionic/libc/arch-common/bionic"
    clang-22 "${cflags[@]}" "${cinc[@]}" -fno-stack-protector -c "$d/crtbegin_so.c" -o "$obj/crtbegin_so.o"
    clang-22 "${target[@]}" "${cinc[@]}" -DANDROID -c "$d/crtend_so.S" -o "$obj/crtend_so.o"
}
