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

# /mnt/project-files refuses files above 500 MiB (524 MB) and the archive is
# about as large as the cache, so bound the cache below that. ccache removes the
# least recently used entries first.
max_cache_size=499MB

log() { echo "shared-ccache: $*"; }
skip() {
  log "$*"
  exit 0
}

read_acpp_version() { sed -n 's/^export ACPP_VERSION=//p'; }

archive_id() { stat -c '%s %Y' "$archive" 2>/dev/null || echo "no archive"; }

# What the local cache was last synchronized with: versions + archive identity.
write_marker() { printf '%s\n' "$versions" "$1" >"$marker"; }

archive_is_usable() {
  [ -f "$archive" ] && [ "$(cat "$versions_file" 2>/dev/null)" = "$versions" ]
}

# Add the archive's entries to the local cache, keeping the newer files.
merge_archive() {
  # Extract aside first so that a bad archive never reaches the local cache.
  # The stats stay local: save uses them to know if this container added entries.
  tmp=$(mktemp -d "$cache_dir.merge.XXXXXX") &&
    tar --zstd -xf "$archive" --strip-components=1 --exclude=stats -C "$tmp" &&
    cp -a --update "$tmp/." "$cache_dir/" &&
    rm -rf "$tmp" &&
    ccache --cleanup >/dev/null # recompute the size counters
}

restore() {
  ccache --set-config compiler_check=content

  if [ -f "$marker" ] && [ "$(head -n 2 "$marker")" != "$versions" ]; then
    log "clang or AdaptiveCpp changed since the local cache was filled, clearing it"
    ccache --clear >/dev/null
  fi

  if ! archive_is_usable; then
    write_marker "$(archive_id)"
    if [ -f "$archive" ]; then
      skip "archive was built with other versions, ignoring it (cold build)"
    fi
    skip "no archive yet (cold build)"
  fi

  local id # read before extracting, in case the archive is replaced meanwhile
  id=$(archive_id)
  if [ -f "$marker" ] && [ "$(tail -n 1 "$marker")" = "$id" ]; then
    skip "already up to date with the archive"
  fi

  merge_archive || skip "could not extract the archive, ignoring it (cold build)"
  write_marker "$id"
  log "restored $(du -sh "$cache_dir" | cut -f1) into $cache_dir"
}

# Rerunning a finished build takes a second or two; the timeout stops this from
# starting a long one. (`ninja -n` can't tell: it always reports work, because
# of the globbed directories and the generated version.cpp.)
build_is_complete() {
  [ -x build/shamrock ] && [ -x build/shamrock_test ] &&
    timeout -s INT -k 5 60 build/shamenv_do shammake >/dev/null 2>&1
}

pack_and_upload() {
  ccache --evict-older-than "$max_entry_age" >/dev/null
  ccache --cleanup >/dev/null # apply max_size
  tmp=$(mktemp -d "$cache_dir.save.XXXXXX")
  tar --zstd -cf "$tmp/archive" -C "$cache_dir" --transform 's,^\.,ccache,' \
    --exclude=./tmp --exclude=./lock --exclude=./ccache.conf \
    --exclude="./$(basename "$marker")" .
  cp "$tmp/archive" "$upload"
  cmp "$tmp/archive" "$upload" || skip "not saved: the uploaded copy is corrupted"
  rm -rf "$tmp"
}

save() {
  [ "$(ccache --get-config compiler_check)" = content ] ||
    skip "not saved: run 'restore' before building"
  [ -f "$marker" ] && [ "$(head -n 2 "$marker")" = "$versions" ] ||
    skip "not saved: the local cache was not filled with the current versions"
  git fetch --quiet origin main || skip "not saved: could not fetch origin/main"
  # Main could not use what a branch that changes ACPP_VERSION saves.
  [ "$(git show "FETCH_HEAD:$acpp_env" | read_acpp_version)" = "$acpp_version" ] ||
    skip "not saved: ACPP_VERSION differs from main"
  # Any branch may create a missing or outdated archive. Entries are keyed on
  # file contents, so those of a branch (or of uncommitted changes) are safe.
  if archive_is_usable; then
    git merge-base --is-ancestor FETCH_HEAD HEAD ||
      skip "not saved: the branch does not contain the latest main"
    if [ "$(ccache --print-stats | awk '$1 == "cache_miss" {print $2}')" = 0 ]; then
      skip "not saved: everything was already in the archive"
    fi
  fi
  build_is_complete || skip "not saved: the build in build/ is not complete"

  mkdir -p "$share_dir"
  # Threads run in parallel: merge what the others saved, upload under a unique
  # name, then rename. Start over if the archive was replaced meanwhile. There
  # is no lock (a dead container would keep it): a save landing between the last
  # check and the rename loses its new entries, which only costs a recompile.
  local id synced attempt
  synced=$(tail -n 1 "$marker")
  upload="$archive.tmp.$(hostname).$$"
  for attempt in 1 2 3 give_up; do
    [ "$attempt" != give_up ] || skip "not saved: other threads keep replacing the archive"
    id=$(archive_id)
    if [ "$id" != "$synced" ] && archive_is_usable; then
      log "merging the archive saved by another thread"
      merge_archive || {
        rm -rf "$tmp"
        log "could not extract the archive, replacing it"
      }
    fi
    synced=$id
    pack_and_upload
    [ "$(archive_id)" != "$id" ] || break
  done

  # An archive without a versions file is ignored, so an interruption between
  # the two renames can't pair the archive with the wrong versions.
  echo "$versions" >"$upload.versions"
  archive_is_usable || rm -f "$versions_file"
  id=$(stat -c '%s %Y' "$upload")
  mv -f "$upload" "$archive"
  mv -f "$upload.versions" "$versions_file"
  ccache --zero-stats >/dev/null # so that a repeated save has nothing to do
  write_marker "$id"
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
ccache --set-config max_size="$max_cache_size"

"$1"
