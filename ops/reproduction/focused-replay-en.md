# Repeat focused supplier and bank-account inference

`replay_focused.py` runs the two-field candidate from the exact accepted original checkpoint for each invoice. It rereads the original PDF, applies the pinned Apertus adjudicator to missing supplier UID and payment IBAN, recomputes the ledger lookup, and asks the native model for a fresh payment decision. Existing values and all other extraction fields come from the original checkpoint. Every accepted replay has a private evidence record with the model’s field and final decision calls.

[Production worker, prompts and CSV packager](focused-production/README-en.md)

## Files and hardware

Use the team’s private GPU sandbox with Linux/amd64, one NVIDIA Tesla T4, Docker with NVIDIA device access, and an already installed copy of the focused container. Its OCI digest is `sha256:cff8889fef6986a96ed040b6efafd3baf8fcd5f6d63573221637d98e25c4b85c`. The recorded native profile is NF4 double quantization with FP32 compute. The container verifies the model snapshot’s file inventory, lengths and hashes before loading. The initial plan and completion digests should come from the team’s authenticated private receipts.

The command planner and comparator require Python 3.11 or newer. Put `replay_focused.py` beside the existing `reconstruct.py` from the original submission. The private files referenced below must all be within the working directory on the sandbox. Start with a new output directory.

| Variable | Private input or output |
| --- | --- |
| `TOOLS` | Directory containing the two Python files. |
| `DATA` | Organizer directory with blank `submission.csv`, `elsinore.sqlite`, `train/` and `test/` PDF files. |
| `SEAL`, `MAP_SHA` | Verified original archive directory containing `case-map.json` and content-addressed `objects/`, and the independently authenticated case-map SHA-256. |
| `PLAN`, `PLAN_SHA` | Signed-off focused candidate’s private `plan.json` and its SHA-256. The plan must bind all 208 PDF and original checkpoint hashes. |
| `SNAPSHOT` | The directory holding the 14 pinned official Apertus files. The model revision is `1519de0ae7f3d114879291810a58259966f64c99`. |
| `OUT` | A fresh private output directory inside the sandbox workspace and separate from the inputs. |

## Run all invoices or a selected position

The default invocation keeps one model warm for 208 cases. It writes the 200 test rows in official template order to `$OUT/focused-native/replayed.csv`. The eight development controls have separate private JSON records. Run the generated command on the authorized T4 host.

```sh
umask 077
mkdir -m 700 "$OUT"
python3 -I -B "$TOOLS/replay_focused.py" commands \
  --dataset "$DATA" --seal "$SEAL" --map-sha256 "$MAP_SHA" \
  --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --snapshot "$SNAPSHOT" \
  --output "$OUT" > "$OUT/native-command.sh"
sh -e "$OUT/native-command.sh"
```

For a single private manifest position, add `--position "$POSITION"` to the planner. Several positions can be supplied. For the original schedule, use `--shard 0` through `--shard 17`, each with its own output directory. Each container repeats the strided cases of its shard with a private warm model. The command mounts the original case map, selected checkpoints and PDFs, ledger, blank template, weights and code read-only. It disables external networking. The model’s HTTP transport uses loopback inside the container.

The inference process creates `focused-native/` exclusively. After a failed or interrupted run, its finished case files remain available for diagnosis. Use a fresh output directory to repeat an incomplete selection. Only a complete execution produces `complete.json` and prints its SHA-256.

## Compare the repeat with an audited candidate

After inference has completed, provide the private reference CSV from the final candidate archive and its independently verified SHA-256. The comparator validates physical UTF-8 CSV records, sorted compact extraction JSON, LF line endings and organizer order. The prediction command has no reference CSV mount. Run the comparator inside the authorized workspace.

```sh
python3 -I -B "$TOOLS/replay_focused.py" compare \
  --dataset "$DATA" --seal "$SEAL" --map-sha256 "$MAP_SHA" \
  --plan "$PLAN" --plan-sha256 "$PLAN_SHA" \
  --run "$OUT/focused-native" "$COMPLETION_SHA" \
  --reference "$REFERENCE_CSV" --reference-sha256 "$REFERENCE_SHA"
```

Supply additional `--run DIRECTORY SHA256` pairs to combine disjoint completed shards. The report gives exact test-row matches and coverage. It includes the reconstructed full CSV digest when all 200 test positions are present. For a whole run, it also checks the bytes of the saved `replayed.csv` against the completion digest and the native rows. A reference mismatch returns exit code 3. The private per-case JSON contains OCR evidence and invoice values.

## Scope of the evidence

Azure CPU build `dtjw` passed all 16 synthetic tests. A simulated full run produced 200 byte-exact test records and eight control records. The tests used the real loopback HTTP transport, read an actual SQLite fixture and processed a fictional PDF through Poppler and Tesseract. They also rejected a modified CSV, a missing CSV and a symbolic link to identical bytes. The earlier CPU build `dtjf` verified all five historical inference modules, exercised source restoration and recognized a fictional PDF in both OCR modes. These checks used zero organizer documents and made zero genuine model calls. [CPU verification record](focused-replay-cpu-proof.json)

The registered independent panel comprised 24 suppliers. Weighted extraction rose from 0.70609 to 0.74936 and the organizer product from 0.35304 to 0.37468. Both arms held all 24 invoices. Three invoices were payable. The formal result was inconclusive. This experiment measured prediction quality on that panel. Byte-for-byte repeatability of a particular focused candidate requires a completed prediction run and comparison against that candidate’s audited bytes.

The original entry used seven historical worker images. Its separate archive reconstructed all 200 submitted test rows exactly, and one independently selected submitted PDF reproduced its exact original row in a fresh native run. Those results describe the original entry.

The focused plan binds the raw bytes of each archived original checkpoint, including timing and generation counters. A freshly generated original checkpoint can reproduce the extraction yet have a different raw digest. This command requires access to the original archive. To measure the original stage separately from the organizer PDFs, use the original native replay tool. End-to-end equality from fresh baseline inference through the focused candidate would require an additional comparison of both stages. The lean invoice-number and issue-date method has a separate inference procedure and separate receipts.

The five focused inference modules built into the recorded OCI image have aggregate SHA-256 `f8868980172fea3867c943e221a28251f713bca2a648516bcfdd2340e2eac05f`. Four portable evidence sources and the instructions for restoring the exact fifth module are recorded in [the source inventory](focused-source/README-en.md).

## Repeat the synthetic checks

On the authorized sandbox, set `IMAGE` to the full digest-pinned local image and `TOOLS` to this directory. The three test modules need no model weights or organizer files. They create their own temporary PDF and SQLite database.

```sh
docker run --rm --pull=never --platform=linux/amd64 --network=none --read-only \
  --cap-drop=ALL --security-opt=no-new-privileges --tmpfs /tmp:rw,size=512m \
  --env HF_HUB_OFFLINE=1 --env HOME=/tmp --workdir /reproduction \
  --mount "type=bind,src=$TOOLS,dst=/reproduction,readonly" \
  --entrypoint python3 "$IMAGE" -B -m unittest test_replay_focused test_pipeline test_physical_csv
```
