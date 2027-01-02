# Standalone Teto build

The [build script](build.sh) compiles the `libberberis_arm64` target from
[Android.bp](Android.bp) for Android 17 x86_64, API 37. It uses Clang 22 and
Ninja. The ARM64 guest libraries and system image remain separate.

## Host

Use x86_64 Ubuntu 26.04 on Linux or WSL with SSE4.2 and POPCNT available.
Run the commands from the repository root as a regular user, on a Linux
filesystem that supports executable files and symbolic links.

| Task | Host requirements on Ubuntu 26.04 |
|---|---|
| Build | Bash, Python 3.12 or newer, GNU coreutils and `flock` (util-linux) |
| Fetch and unpack packages | curl with HTTPS support and `dpkg-deb` (dpkg) |
| Run the bundled LLVM tools and Ninja | `libc6`, `libgcc-s1`, `libstdc++6`, `libffi8`, `libedit2`, `libtinfo6`, `libbsd0`, `libmd0`, `zlib1g`, `libzstd1` |
| Read an Android image | `debugfs` (e2fsprogs) and the EROFS reader's runtime libraries `libc6`, `libselinux1`, `libpcre2-8-0`, `liblz4-1`, `liblzma5`, `libzstd1`, `libxxhash0` |

The build prepares Clang, LLD, Ninja, `fsck.erofs` and `libdeflate` under
`dependencies/tools/`. The host image reader requirements also apply
when [deploying to Droidloom](#deploy-to-droidloom).

## Build

```bash
./build.sh
(cd out && sha256sum -c SHA256SUMS)
```

The first run downloads the pinned Ubuntu packages, AOSP archives and
[Droidloom Android image package](https://github.com/denialwm/droidloom/releases/tag/packages)
`droidloom-image_0.1.0-75_amd64.deb`. The script extracts the image in a
temporary directory and keeps 29 x86_64 libraries for linking and ABI checks.
It never installs the packages or starts Android.

| Command | Effect |
|---|---|
| `./build.sh --prepare` | Prepare and verify dependencies only |
| `./build.sh --check` | Verify the prepared directories and their lock files without downloading |
| `./build.sh --offline` | Compile using the local dependency trees or cached archives |
| `JOBS=4 ./build.sh` | Limit Ninja to four parallel jobs. The default is seven |
| `./build.sh --help` | Show the input options |

### Local Android inputs

On first preparation, choose one of these commands to skip the image download.
Use `--image` for an EROFS system image or `--abi-from` for extracted libraries.
The latter also skips image extraction.

```bash
./build.sh --prepare --image /path/to/system.img
./build.sh --prepare --abi-from /path/to/android-abi
```

Both paths verify the same [29 build inputs](tools/standalone/android-abi.sha256)
under `system/lib64/` and `apex/com.android.runtime/lib64/bionic/`. Repacking
the image is fine if these files still match. The build reuses an existing
`dependencies/android-abi/` directory. Move it aside before importing new inputs.

> [!NOTE]
> The checksums pin the libraries used to build Teto. The installed Android
> system can use different binaries if they pass the [runtime ABI checks](#runtime-compatibility).

### Offline transfer

Copy the prepared `dependencies/` directory to another matching host,
preserving permissions and symbolic links. Alternatively, supply the cached
archives in `dependencies/cache/debs/` and `dependencies/cache/sources/`
together with the image package in `dependencies/cache/` or an explicit
`--image` or `--abi-from` input. Run `./build.sh --offline`.

## Files and checks

| Path | Contents |
|---|---|
| `dependencies/tools/`, `dependencies/sysroot/` | Local compiler, linker, Ninja, host headers and startup objects |
| `dependencies/aosp17/`, `dependencies/android-abi/` | Platform source inputs, link libraries and reference proxies |
| `dependencies/*.json` | Verification records for the prepared trees. Keep these when copying dependencies |
| `out/build/` | Generated headers, host generator, objects and unstripped library |
| `out/libberberis_arm64.so` | Stripped Android translation core |
| `out/SHA256SUMS` | SHA-256 of the published translation core |

The [memory observer ABI](docs/memory-api.md) is part of the core. Optional
plugins are installed and managed by the Android environment.

[Preparation](tools/standalone/prepare.py) checks downloads against the pinned
manifests. Gitiles archives may be repacked, so the build also accepts matching
archive entries and content. Local edits to prepared trees stop the build.
The [ELF checks](tools/standalone/check-abi.py) verify the SONAME, load
alignment, dynamic dependencies, imported symbols, `NativeBridgeItf` and the
symbols used by the 21 Android proxy libraries before publishing the result.

### Clean rebuild

After a successful build, clean only the generated build tree, core and
checksum file. This keeps `dependencies/`, `out/experiment/`, `out/tests/`
and logs. If another build or deployment holds the lock, cleanup stops.

```bash
flock -n out/build.lock rm -r -- out/build out/libberberis_arm64.so out/SHA256SUMS &&
  ./build.sh --offline
```

### Optional ARM64 guest public libraries

The Android environment can supply
`/system_ext/bin/teto-guest/guest-public-libraries.txt`. The [native bridge](native_bridge/native_bridge.cc)
reads it once during initialization. The Android environment provides both
the declaration and the libraries. Deploying Teto leaves both in place.

- Use one ASCII SONAME per line, for example `libExample.so`. LF and CRLF
  are accepted. Empty lines are ignored. Names must start with `lib`, end
  in `.so` and contain only letters, digits, dots, underscores, pluses or
  hyphens. A name may contain up to 255 bytes.
- Use a root-owned regular file of at most 4096 bytes without group or
  other write access. An absent or unreadable file, a symlink or an invalid
  entry disables the entire extension for this initialization.
- The upstream bridge passes the system's shared SONAMEs to both linkers
  and adds the vDSO on the guest side. The [extension](native_bridge/arm64/guest_public_libraries.h)
  appends missing names only to guest links targeting the exported `default`
  namespace that already share both `libc.so` and `libdl.so`. The host
  list and library search paths stay unchanged.

After `./build.sh --prepare`, run the parser and merge tests with the bundled
Clang 22 and host sysroot. The subshell keeps the toolchain environment local.

```bash
(
  source tools/standalone/env.sh
  tools="$deps/tools/usr"
  host="$deps/sysroot"
  mkdir -p out/tests
  clang++-22 --sysroot="$host" --gcc-toolchain="$host/usr" \
    -fuse-ld=lld --ld-path="$tools/bin/ld.lld-22" -std=c++17 -stdlib=libc++ \
    -nostdinc++ -isystem "$tools/lib/llvm-22/include/c++/v1" \
    -L"$tools/lib/x86_64-linux-gnu" tests/standalone/guest_public_libraries.cc \
    -o out/tests/guest-public-libraries
  out/tests/guest-public-libraries
)
```

## Deploy to Droidloom

Run [deploy.sh](deploy.sh) as the configured desktop owner. All deployment
commands use sudo, Python 3.12 or newer, systemd and `/etc/droidloom/cell.json`.
Start Droidloom once to create this file. Active services also require
`droidloomctl` for session checks.

| Stage | Additional requirements |
|---|---|
| Check, install or update | A completed build in `out/` including `build.lock` and `SHA256SUMS`, `dependencies/tools/`, `dependencies/android-abi/`, `flock`, GNU `readelf` (binutils) and the [image reader requirements](#host) |
| Daemon startup | Python 3, GNU `readelf` and the image reader requirements. The installed component includes its own EROFS reader and libdeflate and runs independently of the checkout |
| Uninstall | The deployment scripts and existing installation. Uninstall works without `out/` or `dependencies/` |

| Command | Effect |
|---|---|
| `./deploy.sh` or `./deploy.sh --check` | Verify the build and runtime ABI, then report planned file changes |
| `./deploy.sh --apply` | Install or update the standalone core and systemd drop-in |
| `./deploy.sh --uninstall` | Remove the standalone component and return to the Android image core |
| `python3 -ISB tests/standalone/deploy.py` | Test installation, configuration regeneration, fallback, rollback and uninstall in temporary directories |

> [!IMPORTANT]
> Save work in Android windows before applying changes or uninstalling.
> Changed files require an active session to restart. A stopped session
> stays stopped. An unchanged installation skips the restart.

### Files and startup

| Location | Owner and purpose |
|---|---|
| `/usr/lib/droidloom/teto/` | Teto core, [mount helper](tools/standalone/mounts.py), ABI inspector, EROFS reader, libdeflate and installation manifest |
| `/etc/systemd/system/droidloomd.service.d/90-teto.conf` | [Startup and shutdown hooks](tools/standalone/90-teto.conf) |
| `/var/lib/droidloom/teto/` | Original metadata override and active bridge metadata |
| `/var/backups/droidloom/teto/` | Deployment backups and file journal |

Droidloom supplies the cell configuration. After its startup preparation,
the helper merges the core and bridge metadata entries into
`android_file_overrides`. The supervisor binds both files read-only.
Guest libraries and other overrides retain their original sources.
On shutdown the helper removes its core override and restores the
original metadata mapping, if present. Each start uses the current guest
library configuration. The installer requires the image core as the
baseline. Remove any other core override before installing Teto.

### Runtime compatibility

Deployment and every daemon start run the [ABI inspector](tools/standalone/bridge_abi.py)
as the desktop owner. It reads the configured EROFS system image, runtime APEX
and applicable file overrides. It inspects ELF data without executing Android code.

| Boundary | Checks |
|---|---|
| Android to Teto | x86_64 host, ARM64 guest, ELF architecture, SONAME, `NativeBridgeItf` callback version and table size |
| Teto to Android | Resolve strong imports against the direct dependencies, including symbol type, version and named provider |
| Proxies to Teto | Inspect the required proxies and additional declared proxies for their imports from the translation core |

Android release numbers, image digests and stock library hashes do not
decide compatibility. The output checksum protects the installed core.
The guest library metadata remains owned by its provider. Host proxy
hashes in the active metadata describe the files inspected at startup.

The build checks internal [thread layout offsets](guest_os_primitives/guest_thread.cc).
ELF symbols cannot prove that a rebuilt proxy uses the same private field
offsets. When inspection fails, the startup hook leaves the image core
in effect and logs the reason in the `droidloomd.service` journal. The next
start repeats the checks. A failed deployment or restart check triggers
rollback. An active cell is verified using the host PID reported by
`droidloomctl` and the mounted files.
