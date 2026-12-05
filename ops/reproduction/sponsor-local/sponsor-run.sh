#!/usr/bin/env bash
# Run on the sponsor's Linux/amd64 machine. Build the entry image and stage weights before disconnecting.
set -euo pipefail

mode=${1:?Use focused8, foster-one or raw70}
case "$mode" in focused8|foster-one|raw70) ;; *) exit 2 ;; esac
: "${FOSTER_IMAGE:?Set the locally built entry runtime image}"
: "${SPONSOR_DATA:?Set the absolute private input directory}"
: "${SPONSOR_OUTPUT:?Set the absolute private output directory}"
: "${SPONSOR_SNAPSHOT:?Set the absolute directory of pinned checkpoint files for this stage}"
reproduction=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
output=$(realpath -e -- "$SPONSOR_OUTPUT")
data=$(realpath -e -- "$SPONSOR_DATA")
snapshot=$(realpath -e -- "$SPONSOR_SNAPSHOT")
image=$(docker image inspect --format '{{.Id}}' "$FOSTER_IMAGE")

if [[ -z $image || $output == "$data" || $output == "$data/"* || $data == "$output/"* ||
      $output == "$snapshot" || $output == "$snapshot/"* || $snapshot == "$output/"* ]]; then
  echo "Separate the private data, model, and output mounts." >&2
  exit 2
fi
if [[ $(id -u) == 0 ]]; then
  echo "Run as the non-root account that owns the private data and output directories." >&2
  exit 2
fi

args=(run --rm --pull=never --platform=linux/amd64 --network=none --log-driver=none
  --read-only --cap-drop=ALL --security-opt=no-new-privileges --pids-limit=1024
  --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,exec,nosuid,nodev,size=4g,mode=1777
  --env HOME=/tmp --env HF_HOME=/tmp/hf --env HF_HUB_OFFLINE=1 --env HF_HUB_DISABLE_TELEMETRY=1
  --env TOKENIZERS_PARALLELISM=false
  --mount "type=bind,src=$reproduction,dst=/audit/reproduction,readonly"
  --mount "type=bind,src=$data/pdfs,dst=/inputs/pdfs,readonly"
  --mount "type=bind,src=$data/ledger.sqlite,dst=/inputs/ledger.sqlite,readonly"
  --mount "type=bind,src=$snapshot,dst=/model,readonly")
if [[ $mode == focused8 ]]; then
  case ${SPONSOR_MANIFEST:-ids.csv} in
    ids.csv) manifest=ids.csv; option=--ids ;;
    submission.csv) manifest=submission.csv; option=--template ;;
    *) echo "Select ids.csv or submission.csv." >&2; exit 2 ;;
  esac
  mkdir -m 700 -p -- "$output/focused"
  docker "${args[@]}" --gpus device=0 --cpus=8 --memory=56g \
    --mount "type=bind,src=$data/$manifest,dst=/inputs/manifest.csv,readonly" \
    --mount "type=bind,src=$output/focused,dst=/out" --entrypoint python3 "$image" -I -B \
    /audit/reproduction/sponsor-local/sponsor_batch.py --pdf-dir /inputs/pdfs --ledger /inputs/ledger.sqlite \
    "$option" /inputs/manifest.csv --snapshot /model --output-dir /out/result
elif [[ $mode == foster-one ]]; then
  : "${SPONSOR_HEAD_SOURCE:?Set the directory containing the pinned candidate.py and native.py}"
  : "${SPONSOR_HEAD_BUNDLE:?Set the directory containing the pinned Foster-One Hub release}"
  : "${SPONSOR_FOCUSED_RECEIPT_SHA:?Set the SHA-256 from the trusted focused run}"
  source_dir=$(realpath -e -- "$SPONSOR_HEAD_SOURCE")
  bundle=$(realpath -e -- "$SPONSOR_HEAD_BUNDLE")
  mkdir -m 700 -p -- "$output/foster-one"
  docker "${args[@]}" --gpus device=0 --cpus=8 --memory=56g \
    --mount "type=bind,src=$source_dir,dst=/head/source,readonly" \
    --mount "type=bind,src=$bundle,dst=/head/bundle,readonly" \
    --mount "type=bind,src=$output/focused/result,dst=/inputs/focused,readonly" \
    --mount "type=bind,src=$output/foster-one,dst=/out" --entrypoint python3 "$image" -I -B \
    /audit/reproduction/sponsor-local/foster_one.py --focused-dir /inputs/focused --pdf-dir /inputs/pdfs \
    --ledger /inputs/ledger.sqlite --snapshot /model --source /head/source --bundle /head/bundle \
    --focused-receipt-sha256 "$SPONSOR_FOCUSED_RECEIPT_SHA" --output-dir /out/result
else
  : "${SPONSOR_70B_SOURCE:?Set the absolute directory containing the five pinned 70B source files}"
  source_dir=$(realpath -e -- "$SPONSOR_70B_SOURCE")
  receipt_option=()
  if [[ -n ${SPONSOR_FOCUSED_RECEIPT_SHA:-} ]]; then
    receipt_option=(--focused-receipt-sha256 "$SPONSOR_FOCUSED_RECEIPT_SHA")
  fi
  mkdir -m 700 -p -- "$output/raw70"
  docker "${args[@]}" --cpus=24 --env OMP_NUM_THREADS=24 --env MKL_NUM_THREADS=24 \
    --env HF_ENABLE_PARALLEL_LOADING=false \
    --mount "type=bind,src=$source_dir,dst=/opt/foster70-source,readonly" \
    --mount "type=bind,src=$output/focused/result,dst=/inputs/focused,readonly" \
    --mount "type=bind,src=$output/raw70,dst=/out" --entrypoint python3 "$image" -I -B \
    /audit/reproduction/sponsor-local/decision70.py --focused-dir /inputs/focused --pdf-dir /inputs/pdfs \
    --ledger /inputs/ledger.sqlite --snapshot /model --source /opt/foster70-source --output-dir /out/result \
    "${receipt_option[@]}"
fi
