#!/usr/bin/env bash
# Fetch the four Qwen4 A3 v10 source snapshots without following branch tips.
set -euo pipefail

if (( $# > 1 )); then
    echo "Usage: bash checkout.sh [new-directory]" >&2
    exit 2
fi
dest=${1-qwen4-v10}
if [[ -z "$dest" || -e "$dest" || -L "$dest" ]]; then
    echo "Choose a new directory. Existing paths are left untouched." >&2
    exit 2
fi
mkdir -- "$dest"
cd -- "$dest"

fetch_one() {
    local repo=$1 sha=$2 actual
    git init --quiet "$repo"
    git -C "$repo" config core.autocrlf false
    git -C "$repo" remote add origin "https://github.com/JeffDamon/$repo.git"
    git -C "$repo" fetch --quiet --no-tags --depth=1 origin "$sha"
    git -C "$repo" checkout --quiet --detach FETCH_HEAD
    actual=$(git -C "$repo" rev-parse HEAD)
    if [[ "$actual" != "$sha" ]]; then
        printf '%s expected %s but fetched %s\n' "$repo" "$sha" "$actual" >&2
        exit 1
    fi
    printf '%-12s %s\n' "$repo" "$actual"
}

fetch_one VeOmni 962ae1680a7959ef267c122e1b9567a6e9529e76
fetch_one verl d5185ecc9dd7c2c14ed3abcedacefd947dc69a0a
fetch_one vllm 65ada0c40e18d1100deee9c3deb351326a309e82
fetch_one vllm-ascend 215e90939d499cf0c34771e189396d7faaa57059

printf 'Source checkouts are ready in %s\n' "$PWD"
