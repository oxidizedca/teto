// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "berberis/base/config_globals.h"

namespace berberis {
// Chosen at translation time. Keep the additional checks out of the
// default arithmetic path; changing this option requires a fresh process.
inline bool StrictScalarNaN() {
  static const bool enabled = [] {
    ConfigStr setting("BERBERIS_STRICT_SCALAR_NAN", "debug.dl.fp.nan");
    const char* v = setting.get();
    return v && v[0] == '1' && !v[1];
  }();
  return enabled;
}
}  // namespace berberis
