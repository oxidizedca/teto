#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
host=$root/dependencies/sysroot
dir="$b/teto/generated"
dest="$b/teto/host"
mkdir -p "$dest"
cd "$tree"
inc=(-I "$dir" -I intrinsics -I intrinsics/riscv64_to_x86_64 -I "$src/system/core/libcutils/include" -I "$src/system/logging/liblog/include" -I "$src/system/libbase/include")
for h in */include guest_state/riscv64/include intrinsics/{all_to_x86_32_or_x86_64,all_to_x86_64,riscv64_to_all,riscv64_to_x86_64}/include;do inc+=(-I "$h");done
clang++-22 --sysroot="$host" --gcc-toolchain="$host/usr" -fuse-ld=lld --ld-path="$deps/tools/usr/bin/ld.lld-22" -std=gnu++20 -stdlib=libc++ -nostdinc++ -isystem "$deps/tools/usr/lib/llvm-22/include/c++/v1" -L"$deps/tools/usr/lib/x86_64-linux-gnu" -O0 -DANDROID -DNATIVE_BRIDGE_GUEST_ARCH_RISCV64 -DBERBERIS_GUEST_LP64=1 -msse4.2 -ffunction-sections -fdata-sections -Wl,--gc-sections "${inc[@]}" intrinsics/gen_text_asm_intrinsics.cc intrinsics/riscv64_to_x86_64/constants_pool.cc base/mmap_posix.cc -L"$deps/tools/usr/lib/x86_64-linux-gnu/android" -llog -o "$dest/gen_intrinsics"
LD_LIBRARY_PATH="$deps/tools/usr/lib/x86_64-linux-gnu/android:$deps/tools/usr/lib/x86_64-linux-gnu:$host/usr/lib/x86_64-linux-gnu" "$dest/gen_intrinsics" "$dir/berberis/intrinsics/intrinsics.h"
