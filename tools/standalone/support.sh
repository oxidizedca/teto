#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
arch_env x86_64
d=$b/teto/support
mkdir -p "$d"
cd "$d"
compile_part(){
    local f=$src/$1
    local o=${f##*/}.o
    if [[ ${f##*.} == c ]];then
        clang-22 "${cflags[@]}" "${cinc[@]}" -I"$src/external/zlib" -D_LARGEFILE64_SOURCE=1 -DHAVE_UNISTD_H=1 -c "$f" -o "$o"
    else
        clang++-22 "${cxx[@]}" -std=gnu++23 -DINCFS_SUPPORT_DISABLED=1 -DZLIB_CONST -I"$src/system/libziparchive/incfs_support/include" -I"$src/system/libziparchive/include" -I"$src/external/zlib" \
          -I"$src/external/googletest/googletest/include" -I"$src/system/core/libcutils/include" -I"$src/system/libprocinfo/include" -c "$f" -o "$o"
    fi
}
# Keep the verified link order independent of pre-existing archive members.
objects=()
for f in external/zlib/{adler32,crc32}.c system/libbase/file.cpp \
         external/zlib/{inffast,inflate,inftrees}.c \
         system/libbase/{logging,mapped_file,stringprintf,strings,threads}.cpp \
         system/libziparchive/{zip_archive,zip_cd_entry_map}.cc system/libziparchive/zip_error.cpp \
         external/zlib/zutil.c system/libbase/posix_strerror_r.cpp; do
    compile_part "$f"
    objects+=("${f##*/}.o")
done
tmp=$(mktemp -d -p "$d")
llvm-ar-22 rcsD "$tmp/libteto_support.a" "${objects[@]}"
mv -T "$tmp/libteto_support.a" ../libteto_support.a
rmdir "$tmp"
