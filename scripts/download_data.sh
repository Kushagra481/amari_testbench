#!/usr/bin/env bash
# Download the test sequence, the MoE training sequence and the network weights.
set -euo pipefail

AMARI_HOME="${AMARI_HOME:-$HOME/amari}"
TUM="$AMARI_HOME/data/tum"
HUB="$HOME/.cache/torch/hub/checkpoints"
mkdir -p "$TUM" "$HUB"

# Fetch one byte range. Single connections to this server sometimes stall, so a
# slow one is dropped and resumed where it stopped.
part() {  # $1: URL, $2: file, $3: first byte, $4: last byte
    local have
    for _ in $(seq 40); do
        have=$(stat -c %s "$2" 2>/dev/null || echo 0)
        [ $(($3 + have)) -gt "$4" ] && return
        curl -fsSL -r "$(($3 + have))-$4" --speed-limit 200000 --speed-time 10 "$1" >> "$2" || sleep 1
    done
    echo "giving up on $1" >&2
    return 1
}

sequence() {  # $1: freiburg number, $2: sequence name
    local name="rgbd_dataset_freiburg$1_$2" parts=4 size step i jobs=()
    [ -d "$TUM/$name" ] && return
    local url="https://cvg.cit.tum.de/rgbd/dataset/freiburg$1/$name.tgz" base="$TUM/$name.part"
    size=$(curl -fsSIL "$url" | tr -d '\r' | awk 'tolower($1) == "content-length:" { n = $2 } END { print n }')
    step=$((size / parts + 1))

    for i in $(seq 0 $((parts - 1))); do
        part "$url" "$base$i" $((i * step)) $(((i + 1) * step < size ? (i + 1) * step - 1 : size - 1)) &
        jobs+=($!)
    done
    for i in "${jobs[@]}"; do wait "$i"; done

    # gzip checks the integrity of the joined archive while tar unpacks it.
    cat "$base"[0-3] | tar --no-same-owner -xz -C "$TUM"
    rm "$base"[0-3]
}

weights() {  # The file name ends in the first 8 digits of its SHA-256.
    [ -f "$HUB/$1" ] || curl -fsSL --retry 3 -o "$HUB/$1" "https://download.pytorch.org/models/$1"
    local expected; expected="$(basename "$1" .pth)"; expected="${expected##*-}"
    sha256sum "$HUB/$1" | grep -q "^$expected" || { echo "checksum mismatch: $1" >&2; rm "$HUB/$1"; exit 1; }
}

sequence 1 desk &
sequence 3 long_office_household &
weights resnet18-f37072fd.pth &
weights alexnet-owt-7be5be79.pth &
for job in $(jobs -p); do wait "$job"; done

for name in "$TUM"/*/; do echo "$name: $(ls "$name/rgb" | wc -l) frames"; done
