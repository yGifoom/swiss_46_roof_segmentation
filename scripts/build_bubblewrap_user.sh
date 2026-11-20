#!/usr/bin/env bash
# Build upstream bubblewrap without root; do not change kernel/AppArmor policy.
set -euo pipefail
umask 077

. "$HOME/.config/roof-segmentation/env.sh"
uv_bin="$ROOF_TOOL_ROOT/tools/uv/bin/uv"
build_env="$ROOF_TOOL_ROOT/envs/build-tools"
sysroot="$ROOF_TOOL_ROOT/tools/bwrap-sysroot"
prefix="$ROOF_TOOL_ROOT/tools/bubblewrap"
sources="$ROOF_TOOL_ROOT/src/bubblewrap-v0.13.1"
packages="$ROOF_TOOL_ROOT/setup/bwrap-debs"
build_dir="$ROOF_TOOL_ROOT/build/bubblewrap-v0.13.1"
multiarch=$(cc -print-multiarch)
mkdir -p "$packages" "$sysroot" "$ROOF_TOOL_ROOT/src" "$ROOF_TOOL_ROOT/build"

if [ ! -x "$build_env/bin/python" ]; then
    "$uv_bin" venv --python /usr/bin/python3 "$build_env"
fi
"$uv_bin" pip install --python "$build_env/bin/python" \
    --index-url https://pypi.org/simple meson ninja
export PATH="$build_env/bin:$PATH"

# Use Ubuntu's matching development/runtime packages as a private sysroot.
# dpkg-deb only extracts files; this does not install system packages or hooks.
(
    cd "$packages"
    apt-get download libcap-dev libcap2 libselinux1-dev libselinux1 \
        libpcre2-dev libpcre2-8-0 libsepol-dev libsepol2
)
for package in "$packages"/*.deb; do
    dpkg-deb -x "$package" "$sysroot"
done
export PKG_CONFIG_SYSROOT_DIR="$sysroot"
export PKG_CONFIG_LIBDIR="$sysroot/usr/lib/$multiarch/pkgconfig:$sysroot/usr/share/pkgconfig"
export PKG_CONFIG_PATH="$PKG_CONFIG_LIBDIR"
libpath="$sysroot/usr/lib/$multiarch:$sysroot/lib/$multiarch"
pkg-config --modversion libcap libselinux

if [ ! -d "$sources" ]; then
    git clone --depth 1 --branch v0.13.1 https://github.com/containers/bubblewrap.git "$sources"
fi
git -C "$sources" rev-parse HEAD > "$ROOF_TOOL_ROOT/setup/bubblewrap-source-commit.txt"
meson_setup_flags=()
if [ -f "$build_dir/meson-private/coredata.dat" ]; then
    meson_setup_flags+=(--reconfigure)
fi
meson setup "${meson_setup_flags[@]}" "$build_dir" "$sources" --prefix "$prefix" --libdir lib \
    -Dselinux=enabled -Dman=disabled -Dbash_completion=disabled -Dzsh_completion=disabled \
    -Dtests=true -Dbuild_rpath="$libpath" -Dinstall_rpath="$libpath" \
    -Dpython="$build_env/bin/python" --buildtype=release \
    -Dc_link_args="['-L$sysroot/usr/lib/$multiarch', '-L$sysroot/lib/$multiarch']"
meson compile -C "$build_dir" -j 2
meson install -C "$build_dir" --no-rebuild
"$prefix/bin/bwrap" --version
ldd "$prefix/bin/bwrap"

launcher="$HOME/.local/bin/bwrap"
if [ ! -e "$launcher" ] && [ ! -L "$launcher" ]; then
    {
        printf '#!/usr/bin/env bash\n'
        printf '# Prefer a system installation if an administrator provides one later.\n'
        printf 'if [ -x /usr/bin/bwrap ]; then exec /usr/bin/bwrap "$@"; fi\n'
        printf 'exec %q "$@"\n' "$prefix/bin/bwrap"
    } > "$launcher"
    chmod 0700 "$launcher"
else
    echo "Preserving existing launcher: $launcher"
fi

printf '\nBuilt bubblewrap and all required development libraries without root.\n'
printf 'Build directory: %s\n' "$build_dir"
printf 'Retest sandbox: PATH="$HOME/.local/bin:$PATH" codex sandbox linux -- /bin/true\n'
printf 'A successful build cannot override an AppArmor or kernel namespace restriction.\n'
