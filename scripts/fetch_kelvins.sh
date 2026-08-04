#!/usr/bin/env bash
# Fetch the ESA Kelvins Collision Avoidance Challenge corpus (dataset D1).
#
# The ESA media host serves this file slowly, ignores Range requests, and drops
# the connection at arbitrary offsets. It also throttles hard if you retry in a
# tight loop, so this script backs off between attempts rather than hammering.
# A download is only accepted when the byte count matches Content-Length.
set -u
RAW_DIR="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
BASE="https://kelvins.esa.int/media/public/competitions/collision-avoidance-challenge"
ATTEMPTS="${ATTEMPTS:-12}"
BACKOFF="${BACKOFF:-30}"
mkdir -p "$RAW_DIR"

remote_size() {
  curl -sI --max-time 60 "$BASE/$1" \
    | awk 'tolower($1) ~ /^content-length:/ {gsub(/\r/,"",$2); print $2}' | tail -1
}

fetch() {
  local name="$1"
  local dest="$RAW_DIR/$name"
  local expected
  expected="$(remote_size "$name")"
  if [ -z "$expected" ]; then
    echo "$name: could not read Content-Length from server"
    return 1
  fi

  if [ -f "$dest" ] && [ "$(wc -c < "$dest" | tr -d ' ')" = "$expected" ]; then
    echo "$name: already complete ($expected bytes)"
    return 0
  fi

  local attempt got
  for attempt in $(seq 1 "$ATTEMPTS"); do
    echo "$name: attempt $attempt/$ATTEMPTS (need $expected bytes)"
    curl -sL --max-time 1800 --speed-time 120 --speed-limit 2048 \
      -o "$dest.part" "$BASE/$name"
    got="$(wc -c < "$dest.part" 2>/dev/null | tr -d ' ')"
    got="${got:-0}"
    if [ "$got" = "$expected" ]; then
      mv "$dest.part" "$dest"
      echo "$name: complete ($expected bytes)"
      return 0
    fi
    echo "$name: got $got / $expected — backing off ${BACKOFF}s"
    sleep "$BACKOFF"
  done
  echo "$name: FAILED after $ATTEMPTS attempts (best partial: $got bytes)"
  return 1
}

rc=0
fetch train_data.zip || rc=1
fetch test_data.csv || rc=1

if [ -f "$RAW_DIR/train_data.zip" ]; then
  (cd "$RAW_DIR" && unzip -o -q train_data.zip && echo "unzipped train_data.zip")
fi
ls -la "$RAW_DIR"
exit "$rc"
