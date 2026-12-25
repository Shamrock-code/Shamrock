#!/bin/bash
# Share one ccache archive between the cloud containers of a Claude project.
#
#   .claude/tools/shared-ccache.sh restore   # before building
#   .claude/tools/shared-ccache.sh save      # after a complete build
#
# Every thread of a Claude project gets a fresh container, but all of them
# mount the same /mnt/project-files. Without that folder (local checkouts, CI,
# plain cloud sessions) both commands do nothing, so they are always safe to
# call. Problems with the archive are reported and never fail a build: the
# worst case is a cold ccache.
#
# The archive is only valid for one (clang, ACPP_VERSION) pair, recorded in
# shamrock_ccache.versions.txt next to it. ccache can't check this by itself:
# with compiler_check=content (needed because acpp is reinstalled, with new
# mtimes, in each container) it hashes the acpp script but not the clang
# underneath, so a different clang would silently hit stale objects.
set -euo pipefail

# Overridable so that the save path can be tested on a scratch folder.
share_dir="${SHAMROCK_SHARED_CCACHE_DIR:-/mnt/project-files/build-cache}"
archive="$share_dir/shamrock_ccache.tar.zst"
versions_file="$share_dir/shamrock_ccache.versions.txt"
acpp_env=env/machine/debian-generic/acpp/env_built_acpp.sh

# Entries unused for this long are dropped on save, to bound the archive size.
max_entry_age=14d

log() { echo "shared-ccache: $*"; }
skip() {
  log "$*"
  exit 0
}

read_acpp_version() { sed -n 's/^export ACPP_VERSION=//p'; }

# What the local cache was last synchronized with: versions + archive identity.
write_marker() {
  {
    echo "$versions"
    stat -c '%s %Y' "$archive" 2>/dev/null || echo "no archive"
  } >"$marker"
}

archive_is_usable() {
  [ -f "$archive" ] && [ "$(cat "$versions_file" 2>/dev/null)" = "$versions" ]
}

restore() {
  ccache --set-config compiler_check=content

  if [ -f "$marker" ] && [ "$(head -n 2 "$marker")" != "$versions" ]; then
    log "clang or AdaptiveCpp changed since the local cache was filled, clearing it"
    ccache --clear >/dev/null
  fi

  if ! archive_is_usable; then
    write_marker
    if [ -f "$archive" ]; then
      skip "archive was built with other versions, ignoring it (cold build)"
    fi
    skip "no archive yet (cold build)"
  fi

  if [ -f "$marker" ] && [ "$(tail -n 1 "$marker")" = "$(stat -c '%s %Y' "$archive")" ]; then
    skip "already up to date with the archive"
  fi

  # Extract aside first so that a bad archive never reaches the local cache.
  tmp=$(mktemp -d "$cache_dir.restore.XXXXXX")
  if ! tar --zstd -xf "$archive" --strip-components=1 -C "$tmp"; then
    skip "could not extract the archive, ignoring it (cold build)"
  fi
  cp -a --update "$tmp/." "$cache_dir/"
  ccache --cleanup >/dev/null # recompute the size counters after the merge
  ccache --zero-stats >/dev/null
  write_marker
  log "restored $(du -sh "$cache_dir" | cut -f1) into $cache_dir"
}

# Rerunning a finished build takes a second or two; the timeout stops this from
# starting a long one. (`ninja -n` can't tell: it always reports work, because
# of the globbed directories and the generated version.cpp.)
build_is_complete() {
  [ -x build/shamrock ] && [ -x build/shamrock_test ] &&
    timeout -s INT -k 5 60 build/shamenv_do shammake >/dev/null 2>&1
}

save() {
  [ "$(ccache --get-config compiler_check)" = content ] ||
    skip "not saved: run 'restore' before building"
  [ -f "$marker" ] && [ "$(head -n 2 "$marker")" = "$versions" ] ||
    skip "not saved: the local cache was not filled with the current versions"
  git fetch --quiet origin main || skip "not saved: could not fetch origin/main"
  if archive_is_usable; then
    if [ "$(git rev-parse HEAD)" != "$(git rev-parse FETCH_HEAD)" ] ||
      [ -n "$(git status --porcelain --untracked-files=no)" ]; then
      skip "not saved: only a clean, up-to-date main replaces the archive"
    fi
    if [ "$(ccache --print-stats | awk '$1 == "cache_miss" {print $2}')" = 0 ]; then
      skip "not saved: everything was already in the archive"
    fi
  elif [ "$(git show "FETCH_HEAD:$acpp_env" | read_acpp_version)" != "$acpp_version" ]; then
    # Any branch may create a missing or outdated archive, except one that
    # changes ACPP_VERSION: main could not use what it saves.
    skip "not saved: ACPP_VERSION differs from main"
  fi
  build_is_complete || skip "not saved: the build in build/ is not complete"

  ccache --evict-older-than "$max_entry_age" >/dev/null

  mkdir -p "$share_dir"
  tmp=$(mktemp -d "$cache_dir.save.XXXXXX")
  tar --zstd -cf "$tmp/archive" -C "$cache_dir" --transform 's,^\.,ccache,' \
    --exclude=./tmp --exclude=./lock --exclude=./ccache.conf \
    --exclude="./$(basename "$marker")" .

  # Threads run in parallel: upload under a unique name, then rename.
  upload="$archive.tmp.$(hostname).$$"
  cp "$tmp/archive" "$upload"
  cmp "$tmp/archive" "$upload" || skip "not saved: the uploaded copy is corrupted"

  # An archive without a versions file is ignored, so an interruption between
  # the two renames can't pair the archive with the wrong versions.
  echo "$versions" >"$upload.versions"
  archive_is_usable || rm -f "$versions_file"
  mv -f "$upload" "$archive"
  mv -f "$upload.versions" "$versions_file"
  ccache --zero-stats >/dev/null # so that a repeated save has nothing to do
  write_marker
  log "saved $(du -h "$archive" | cut -f1) to $archive"
}

tmp=""
upload=""
cleanup() {
  if [ -n "$tmp" ]; then rm -rf "$tmp"; fi
  if [ -n "$upload" ]; then rm -f "$upload" "$upload.versions"; fi
}
trap cleanup EXIT

case "${1:-}" in
restore | save) ;;
*)
  echo "usage: $0 restore|save" >&2
  exit 2
  ;;
esac

[ -d "$(dirname "$share_dir")" ] || skip "no shared project folder, nothing to do"
for tool in ccache zstd clang-20; do
  command -v "$tool" >/dev/null || skip "$tool is not installed, skipping $1"
done

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
clang_version=$(clang-20 --version | sed -n 's/.*clang version \([0-9.]*\).*/\1/p')
acpp_version=$(read_acpp_version <"$acpp_env")
versions="clang $clang_version
ACPP_VERSION $acpp_version"
cache_dir=$(ccache --get-config cache_dir)
marker="$cache_dir/shamrock-shared-ccache"
mkdir -p "$cache_dir"

"$1"
