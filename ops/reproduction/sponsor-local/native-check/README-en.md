# Reproduce the one-invoice focused 8B check

Run the first of Foster’s two previously rehearsed fictional invoices on a sponsor-owned Tesla T4. The issuer, ledger and expected answer were authored before this check. The protocol fixes the selection at index zero. Only the PDF, ID manifest and ledger go into inference. A separate CPU process compares the frozen result to the private answer. [Registered protocol](registration.json) · [Español](README-es.md)

**Recorded CPU evidence.** Ubuntu 24.04 run `dtpc` regenerated the fixture with the Jammy SQLite writer, reproduced its hash and tested the official scorer with two answer-derived controls. The exact control matched 15 fields. A deliberately changed total and decision matched 14 fields and scored zero on classification and product. A stale digest was rejected. The run made zero model calls. The commands below measure a fresh on-premises prediction. [CPU preflight receipt](ubuntu-preflight.json)

## Measured result on the team's Azure T4

On December 5, 2026, the frozen 8B pipeline produced one 428-byte CSV for the registered fictional invoice. The independent CPU scorer found **14 of 15 exact and normalized field matches**. All 10 populated reference fields matched. Of five expected nulls, four remained null. The model filled `issuer.address.country`, which was absent from the reference. The ledger disposition was correct. The official weighted extraction score was 0.9846153846. With one class present, classification was 1 and the product was 0.9846153846. The complete extraction differed on one field. [Measured receipt and all 15 fields](managed-native-proof.json)

The model made six baseline calls, two focused calls for the issuer UID and one final disposition call, producing 371 tokens. Native load took 40.71 seconds and invoice processing took 53.73 seconds. Azure recorded 298 seconds for the T4 job and 34 seconds for the independent scoring job. Gross compute estimates for preflight, GPU and scoring total $0.169621. [Resource times, price meters and hashes](managed-native-proof.json)

The managed guest verified 14 checkpoint files and backed six shards with kernel-sealed memory files. Inference ran without cloud credentials. The Python audit guard permitted loopback, rejected the off-host address and DNS probes and recorded seven pipeline loopback connections. The host did not grant a private network namespace, and the run did not measure native-library or subprocess egress. The sponsor procedure below uses regular checkpoint files and Docker `--network=none`. Verification on a sponsor-owned host remains open. [Managed isolation evidence](managed-native-proof.json)

## Operator inputs

Use Bash on Ubuntu 24.04/amd64 with system Python 3.12, Git, `dpkg-deb`, NVIDIA-enabled Docker and a non-root Docker user. The private bind mounts require the container’s numeric UID/GID to map to that same host account, as with standard rootful Docker. The GPU stage requests 8 CPUs, 56 GiB RAM and a 16 GiB Tesla T4 at Docker GPU index 0. Set these four variables to absolute paths without commas. [Focused runner and model profile](../README-en.md) · [14-file checkpoint manifest](../../../../selfhost/checkpoint.json)

| Variable | What to provide |
|---|---|
| `ENTRY_REPO` | Authorized Git clone of `20261204-hack-CH-BS-BSL-HackApertus/foster-artificialy-entry` containing the four revisions below. Both historical files come from this repository. |
| `PRIVATE_PARENT` | Existing sponsor-owned directory for separate source exports, the private answer, outputs and the verifier receipt. |
| `JAMMY_DEB` | Ubuntu Jammy amd64 package `libsqlite3-0_3.37.2-2ubuntu0.10_amd64.deb`. From a Jammy repository retaining that version, use `apt download libsqlite3-0:amd64=3.37.2-2ubuntu0.10`. The command below checks its SHA-256 before use. |
| `SPONSOR_SNAPSHOT` | Directory containing the 14 **regular files** for `swiss-ai/Apertus-v1.5-8B` revision `1519de0ae7f3d114879291810a58259966f64c99`, readable by the invoking UID. The loader checks file sizes and hashes. |

## Commands

Build the two local images while their dependencies are available. The GPU and CPU runs below disable external networking. The script records the GPU receipt hash outside the GPU output directory before the scorer opens the reference. For a separate verifier machine, privately transfer the frozen result directory and fixture, and supply that receipt hash through an independent channel.

```bash
set -euo pipefail
umask 077
: "${ENTRY_REPO:?}" "${PRIVATE_PARENT:?}" "${JAMMY_DEB:?}" "${SPONSOR_SNAPSHOT:?}"
test "$(id -u)" -ne 0
export SPONSOR_SNAPSHOT
WORK=$(mktemp -d "$(realpath -e "$PRIVATE_PARENT")/foster-one.XXXXXXXX")
mkdir "$WORK"/{tools,runtime,history,gpu-out,cpu-out}
TOOLS=317ad7516869c12ab521a4622df334d05c6ae6fa67287c6b2f9a05d0d7f6c80f
FLOW=d55be40b2ca8061c2d0aeed945bea0967beff0ee06e66d0743250f2a5013374a
GEN=9586f8755f720bfc46225e9a8bd5a8d44106b5798b16792ee305664db7bff327
PROOF=449166d878258f9d228ca4ead975358371d79cdab1ba65f28217d21b408cecec
CASE=c3d1938a6e790ea45a2c56dc2eed7542374b3c130461676d1b9b33257167808f
check=ops/reproduction/sponsor-local/native-check
build=(.dockerignore Dockerfile offline service selfhost worker verify utils tests)
git -C "$ENTRY_REPO" archive "$TOOLS" "${build[@]}" "$check/prepare.py" "$check/score.py" | tar --no-same-owner --same-permissions -x -C "$WORK/tools"
git -C "$ENTRY_REPO" archive "$FLOW" "${build[@]}" ops/reproduction | tar --no-same-owner --same-permissions -x -C "$WORK/runtime"
git -C "$ENTRY_REPO" show "$GEN:tests/generate_synthetic_invoices.py" > "$WORK/history/generator.py"
git -C "$ENTRY_REPO" show "$PROOF:ops/offline-synthetic-proof.json" > "$WORK/history/prior.json"
sha() { sha256sum < "$1" | cut -c1-64; }
test "$(sha "$JAMMY_DEB")" = 8212df39c047b017e8dc72f7980527087c7e74de83fb9b56093d768058ed2f9a
dpkg-deb -x "$JAMMY_DEB" "$WORK/jammy"
sqlite_lib="$WORK/jammy/usr/lib/x86_64-linux-gnu"
test "$(LD_LIBRARY_PATH="$sqlite_lib" /usr/bin/python3 -I -B -c 'import sqlite3; print(sqlite3.sqlite_version)')" = 3.37.2
LD_LIBRARY_PATH="$sqlite_lib" /usr/bin/python3 -I -B "$WORK/tools/$check/prepare.py" \
  --generator "$WORK/history/generator.py" --historical-receipt "$WORK/history/prior.json" --output-dir "$WORK/fixture"
test "$(sha "$WORK/fixture/fixture.json")" = "$CASE"

export FOSTER_IMAGE=foster-rehearsal:focused-d55be40b
verify_image=foster-rehearsal:verify-317ad751
docker build --platform linux/amd64 --target runtime -t "$FOSTER_IMAGE" "$WORK/runtime"
docker build --platform linux/amd64 --target verify -t "$verify_image" "$WORK/tools"
export SPONSOR_DATA="$WORK/fixture/data" SPONSOR_OUTPUT="$WORK/gpu-out" SPONSOR_MANIFEST=ids.csv
bash "$WORK/runtime/ops/reproduction/sponsor-local/sponsor-run.sh" focused8
batch="$SPONSOR_OUTPUT/focused/result"
sha "$batch/receipt.json" > "$WORK/native-receipt.sha256"
chmod 400 "$WORK/native-receipt.sha256"

docker run --rm --pull=never --platform linux/amd64 --network=none --read-only --cap-drop=ALL \
  --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,nosuid,nodev,mode=1777 \
  --mount "type=bind,src=$WORK/tools/$check/score.py,dst=/audit/score.py,readonly" \
  --mount "type=bind,src=$WORK/fixture,dst=/fixture,readonly" \
  --mount "type=bind,src=$batch,dst=/focused,readonly" \
  --mount "type=bind,src=$WORK/cpu-out,dst=/out" --entrypoint python3 "$verify_image" \
  -I -B /audit/score.py --ids /fixture/data/ids.csv --pdf /fixture/data/pdfs/doc-c00000000001.pdf \
  --ledger /fixture/data/ledger.sqlite --expected /fixture/verify/expected.csv --focused-dir /focused \
  --fixture-manifest /fixture/fixture.json --fixture-sha256 "$CASE" \
  --receipt-sha256 "$(cat "$WORK/native-receipt.sha256")" --output /out/measurement.json
printf '%s\n' "$WORK/cpu-out/measurement.json"
```

The GPU result contains `predictions.csv`, `records.jsonl` and `receipt.json`. The CPU verifier checks their bindings, the PDF, the SQLite bytes and the recomputed ledger flags. An intact prediction can score partially or incorrectly. `measurement.json` gives exact and officially normalized matches for 15 fields, with separate counts for non-null reference fields. A null prediction for a null reference counts as one field match. All 15 exact matches indicate complete raw extraction agreement. Official extraction weights ten fields plus the mean of the five address parts. With one disposition class present, the classification score is the decision’s correctness. The reported product is extraction × classification for this invoice. [Verifier source](score.py)
