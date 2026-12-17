#!/bin/sh
# Install superfluid from a GitHub release.
#
#   curl -fsSL https://basecompute.co/sf/install.sh | sh
#
# Environment:
#   SUPERFLUID_VERSION  a release tag (v0.1.0); default: the latest release
#   SUPERFLUID_NO_BASERT  set to skip installing the baseRT engine
#   SUPERFLUID_PREFIX   where the `superfluid` command goes; default: ~/.local (its bin/)
#   SUPERFLUID_HOME     where releases are kept, side by side; default: ~/.superfluid (versions/)
#
# Nothing runs as root. The release goes under $SUPERFLUID_HOME/versions, linked
# from $SUPERFLUID_PREFIX/bin, so `superfluid self update` can install the next
# one beside it. The baseRT engine is installed where it runs, and one that is
# installed already is left as it is; llama.cpp and MLX install themselves the
# first time a model needs them.
set -eu

REPO="basecompute/superfluid"
PREFIX="${SUPERFLUID_PREFIX:-$HOME/.local}"
VERSION="${SUPERFLUID_VERSION:-latest}"

say() { printf 'superfluid: %s\n' "$*"; }
fail() { printf 'superfluid: %s\n' "$*" >&2; exit 1; }
# The prefix as a person reads it, ~ for $HOME; spelled out, as bash's ${PREFIX/#$HOME/~} stops dash.
shown() { case "$1" in "$HOME"/*) printf '~%s' "${1#"$HOME"}" ;; *) printf '%s' "$1" ;; esac; }

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) target=aarch64-apple-darwin ;;
  Linux-x86_64) target=x86_64-unknown-linux-gnu ;;
  Linux-aarch64 | Linux-arm64) target=aarch64-unknown-linux-gnu ;;
  Darwin-x86_64) fail "Intel Macs are not supported; build from source (see docs/getting_started/installation.md)" ;;
  # Git Bash, MSYS2 and Cygwin on Windows: the release there has an installer of its own.
  MINGW*|MSYS*|CYGWIN*) fail "on Windows, install from PowerShell instead: irm https://basecompute.co/sf/install.ps1 | iex" ;;
  *) fail "no release for $(uname -s) $(uname -m); build from source (see docs/getting_started/installation.md)" ;;
esac

command -v curl >/dev/null 2>&1 || fail "curl is required"
command -v tar >/dev/null 2>&1 || fail "tar is required"
if command -v shasum >/dev/null 2>&1; then
  sha256() { shasum -a 256 "$1" | awk '{print $1}'; }
elif command -v sha256sum >/dev/null 2>&1; then
  sha256() { sha256sum "$1" | awk '{print $1}'; }
else
  fail "shasum or sha256sum is required to check the download"
fi

name="superfluid-$target"
if [ "$VERSION" = latest ]; then
  base="https://github.com/$REPO/releases/latest/download"
else
  base="https://github.com/$REPO/releases/download/$VERSION"
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT INT TERM

say "downloading $name ($VERSION)"
curl -fsSL --proto '=https' --tlsv1.2 --retry 3 -o "$tmp/$name.tar.gz" "$base/$name.tar.gz" \
  || fail "could not download $base/$name.tar.gz"
curl -fsSL --proto '=https' --tlsv1.2 --retry 3 -o "$tmp/$name.tar.gz.sha256" "$base/$name.tar.gz.sha256" \
  || fail "could not download its checksum"
want="$(awk '{print $1}' "$tmp/$name.tar.gz.sha256")"
have="$(sha256 "$tmp/$name.tar.gz")"
[ "$want" = "$have" ] || fail "checksum mismatch: expected $want, got $have"

tar -xzf "$tmp/$name.tar.gz" -C "$tmp"
chmod +x "$tmp/$name"/bin/superfluid* "$tmp/$name"/libexec/superfluid/superfluid-worker-*
# A release from before `self install` has no `self` command and exits 2 with
# its usage; only that release is placed by the installed superfluid when there
# is one, else copied in place, never through a link. Any other failure (a copy
# that does not start, a lock not taken) stops here: copying that release in
# place would install exactly what was refused.
status=0
"$tmp/$name/bin/superfluid" self install --from "$tmp/$name" --prefix "$PREFIX/bin" || status=$?
if [ "$status" -eq 0 ]; then
  :
elif [ "$status" -ne 2 ]; then
  fail "the release was not installed (see above)"
elif [ -L "$PREFIX/bin/superfluid" ]; then
  "$PREFIX/bin/superfluid" self install --from "$tmp/$name" --prefix "$PREFIX/bin" \
    || fail "the installed superfluid did not place the release (see above)"
  say "placed by the installed superfluid, since this release cannot place itself"
else
  say "this release places itself the old way: copied into $(shown "$PREFIX")/bin"
  mkdir -p "$PREFIX/bin" "$PREFIX/libexec/superfluid"
  for f in "$tmp/$name"/bin/*; do
    [ -L "$PREFIX/bin/$(basename "$f")" ] && rm -f "$PREFIX/bin/$(basename "$f")"
    cp "$f" "$PREFIX/bin/"
  done
  cp "$tmp/$name"/libexec/superfluid/* "$PREFIX/libexec/superfluid/"
  chmod +x "$PREFIX"/bin/superfluid* "$PREFIX"/libexec/superfluid/superfluid-worker-*
fi

say "installed $("$PREFIX/bin/superfluid" --version) to $(shown "$PREFIX")/bin"

# The baseRT engine ships for Apple silicon, Linux arm64 (CUDA) and Linux
# x86-64 with an AMD Strix Halo or Strix Point GPU (ROCm); install it where it
# runs so .base bundles serve without a first-use wait. On x86-64 it is tried
# only with an AMD GPU (the amdgpu driver's /dev/kfd), and superfluid says
# whether that GPU is one baseRT's engine runs on. llama.cpp and MLX install
# themselves the first time a model needs them.
basert=""
case "$target" in
  aarch64-apple-darwin | aarch64-unknown-linux-gnu) basert=1 ;;
  x86_64-unknown-linux-gnu) if [ -e /dev/kfd ]; then basert=1; fi ;;
esac
if [ -n "$basert" ] && [ -z "${SUPERFLUID_NO_BASERT:-}" ]; then
  # An engine that is installed stays as it is. Installing again would replace
  # the one of the same name, which may be a build of your own (runtime install
  # --from), and its name would not show the change. `runtime versions --json`
  # names the default install, or null with none; sed and grep read it, as
  # neither jq nor python has to be here. A release from before `runtime
  # versions` exits 2 with its usage and cannot be asked: the installs are read
  # where every release keeps them, a folder each with its runtime.json under
  # runtimes/basert in superfluid's home, `current` linking to the default.
  # Any other answer leaves the engine alone: it does not say there is none.
  status=0
  listed="$("$PREFIX/bin/superfluid" runtime versions basert --json 2>/dev/null)" || status=$?
  have=""
  if [ "$status" -eq 0 ]; then
    have="$(printf '%s\n' "$listed" | sed -n 's/.*"default": *"\([^"]*\)".*/\1/p' | head -n 1)"
  elif [ "$status" -eq 2 ]; then
    installs="${SUPERFLUID_HOME:-$HOME/.superfluid}/runtimes/basert"
    if [ -e "$installs/current/runtime.json" ]; then
      have="$(cd -P "$installs/current" 2>/dev/null && basename "$PWD")" || have=""
    fi
    if [ -z "$have" ]; then
      for manifest in "$installs"/*/runtime.json; do
        if [ -e "$manifest" ]; then have="$(basename "$(dirname "$manifest")")"; break; fi
      done
    fi
  fi
  if [ -n "$have" ]; then
    say "the baseRT engine is installed already ($have) and stays as it is; superfluid runtime update basert installs a newer one"
  elif [ "$status" -eq 2 ] || { [ "$status" -eq 0 ] && printf '%s\n' "$listed" | grep -q '"default": *null'; }; then
    "$PREFIX/bin/superfluid" runtime install basert \
      || say "the baseRT engine was not installed; .base bundles need it (superfluid runtime install basert), GGUF and MLX models do not"
  else
    say "superfluid runtime versions basert did not say whether a baseRT engine is installed, so none was; .base bundles need one (superfluid runtime install basert), GGUF and MLX models do not"
  fi
fi
case ":$PATH:" in
  *":$PREFIX/bin:"*) ;;
  *) say "add $PREFIX/bin to your PATH, e.g.: export PATH=\"$PREFIX/bin:\$PATH\"" ;;
esac
if [ -n "$basert" ]; then
  say "get started: superfluid serve basecompute/Qwen3.8-27B"
else
  say "get started: superfluid serve unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M"
fi
