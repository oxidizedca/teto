// SPDX-License-Identifier: Apache-2.0
#include "../../native_bridge/arm64/guest_public_libraries.h"

#include <cassert>

int main() {
  using namespace berberis::guest_public_libraries;
  const auto libs = Parse("libOne.so\r\n\nlibTwo-1.0.so\nlibOne.so");
  std::string list = "libc.so:libdl.so:linux-vdso.so.1:libOne.so";
  Extend(libs, list);
  Extend(libs, list);
  assert(list == "libc.so:libdl.so:linux-vdso.so.1:libOne.so:libTwo-1.0.so");

  for (auto initial : {"", "libc.so", "libdl.so", "libc.so:libdl.so.extra", "xlibc.so:libdl.so"}) {
    std::string partial = initial;
    Extend(libs, partial);
    assert(partial == initial);
  }
  for (auto bad : {"libA.so:libB.so", "/libA.so", "lib/a.so", "lib*.so", "libA.so ", "lib.so"}) {
    assert(Parse(std::string("libGood.so\n") + bad).empty());
  }
  assert(Parse(std::string("libA.so\0libB.so", 15)).empty());
  assert(Parse(std::string(kMaxBytes, '\n') + "libA.so").empty());
  assert(Parse("lib" + std::string(250, 'x') + ".so").empty());
  assert(Parse("").empty());
}
