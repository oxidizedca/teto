// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace berberis::guest_public_libraries {

using Libraries = std::vector<std::string>;
inline constexpr size_t kMaxBytes = 4096;

// An invalid entry rejects the whole declaration. Never interpret paths or
// namespace-list separators from the file.
inline Libraries Parse(std::string_view input) {
  if (input.size() > kMaxBytes) return {};
  Libraries names;
  while (!input.empty()) {
    auto end = input.find('\n');
    auto name = input.substr(0, end);
    input.remove_prefix(end == input.npos ? input.size() : end + 1);
    if (!name.empty() && name.back() == '\r') name.remove_suffix(1);
    if (name.empty()) continue;
    if (name.size() <= 6 || name.size() > 255 || name.substr(0, 3) != "lib" ||
        name.substr(name.size() - 3) != ".so" ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._+-") !=
            name.npos) {
      return {};
    }
    names.emplace_back(name);
  }
  return names;
}

inline bool Contains(std::string_view list, std::string_view name) {
  while (!list.empty()) {
    auto end = list.find(':');
    if (list.substr(0, end) == name) return true;
    if (end == list.npos) break;
    list.remove_prefix(end + 1);
  }
  return false;
}

inline void Extend(const Libraries& names, std::string& guest_list) {
  if (!Contains(guest_list, "libc.so") || !Contains(guest_list, "libdl.so")) return;
  for (const auto& name : names) {
    if (!Contains(guest_list, name)) {
      guest_list += ':';
      guest_list += name;
    }
  }
}

}  // namespace berberis::guest_public_libraries
