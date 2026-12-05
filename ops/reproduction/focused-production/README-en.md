# Focused candidate production source

The focused candidate uses the original 208 accepted checkpoints, reads each invoice PDF again, and asks the pinned Apertus model to adjudicate a missing supplier UID or payment IBAN. It recomputes the payment-ledger evidence and obtains a fresh native disposition for every invoice, including those where both identifiers were already present. The 200 test records follow the organizer’s template order. The eight training controls have separate private records. [Production fingerprints](production-profile.json)

## Identify the recorded method

| Component | Production identity |
| --- | --- |
| Model | `swiss-ai/Apertus-v1.5-8B` at `1519de0ae7f3d114879291810a58259966f64c99` |
| Focused Linux/amd64 image | Azure build `dtaq`, OCI `sha256:cff8889fef6986a96ed040b6efafd3baf8fcd5f6d63573221637d98e25c4b85c` |
| Execution | NVIDIA Tesla T4, NF4 double quantization, FP32 compute, 4,096-token context |
| Native source | Five inference modules with aggregate SHA-256 `f8868980172fea3867c943e221a28251f713bca2a648516bcfdd2340e2eac05f` |
| Released worker | Two-member ZIP, SHA-256 `caf89e28349a14bc5aea3b47528a880c3369b3b884f66c084e2a9e946e642dce` |
| Original allocation | Phase `focused_candidate`, 18 strided shards over 200 test records and eight controls |
| Frozen release | `2d390d728ba099d4ba40208bb42d448f7ca63535ae76562f5ad954ebb2ebccbc` |
| Frozen plan | `367a3f92600a29815baf8dcad6d01a9b68908b830a0a3dd3fb721e0f0ab09a08` |

The historical first stage used seven worker revisions, which together produced the original 200 test and eight control checkpoints. The focused stage uses the same native code and weights on every case. For each missing field it draws options from printed evidence, asks the native model to select an option and, when a value is selected, asks it to confirm the role. It passes the resulting extraction and ledger flags to the decision model. The normal disposition path uses greedy generation with a 48-token budget. A model error can invoke the existing native two-option recovery. Its frozen sources specify the exact prompts, token processing and recovery behavior. [Prompt and decoding fingerprint](prompt/expected.json)

## Verify the source without invoice data

From the checkout, set `ENTRY` to its absolute root and `PRODUCTION` to `$ENTRY/ops/reproduction/focused-production`. Python 3.11 or later suffices for the source checks. The first command derives the seven fixed system-message SHA-256 values from the source and checks the local model manifest. The optional offline Git check verifies the historical `offline/run.py` and `service/server.py` byte-for-byte at commit `c2b8e45cf57c98f8f097d5ff126eb702b2bf5be65743eca88abf3c1a68d233d9`. In the authorized local production image, optionally supply `--oci-root /` to also verify the actual installed historical files. Invoice-specific text, candidate ordering and ledger evidence enter the user messages at runtime.

```sh
python3 -I -B "$PRODUCTION/prompt/verify.py" --entry-root "$ENTRY"
python3 -I -B "$PRODUCTION/prompt/verify.py" --entry-root "$ENTRY" --git-history
```

For the exact cloud worker, obtain the team’s private JSON file with six credential-free coordinates. Its keys are `ACCOUNT` (storage account), `CONTAINER` (blob container), `REGISTRY` (registry hostname), `OUTPUT` and `SOURCE` (namespace UUIDs alone), and `JOB_NAME` (job name). Use a private output directory inside the current workspace. The first command recomputes and verifies the archive and all source hashes in memory. The second also creates a new directory with the historical ZIP members, ZIP, bootstrap and combined native runner. The last command restores the complete five-file inference source from that runner and the four tracked evidence modules.

```sh
umask 077
python3 -I -B "$PRODUCTION/restore/restore.py" --coordinates "$COORDINATES" --verify-only
python3 -I -B "$PRODUCTION/restore/restore.py" --coordinates "$COORDINATES" --output "$PRIVATE_WORKER"
python3 -I -B "$ENTRY/ops/reproduction/focused-source/materialize.py" \
  --runner-file "$PRIVATE_WORKER/combined_run.py" --output "$PRIVATE_INFERENCE"
```

## Replay the candidate

Use the authorized archive, verified original map, organizer PDFs and ledger, original model snapshot, frozen plan listed above and locally available image on the original T4 profile. The bilingual replay guides give the exact commands to run all 208 inputs with one warm model, match the original 18-way allocation, repeat an individual position, or compare a disjoint set of completed shards to an independently audited candidate CSV. The CSV comparison checks the physical bytes, including UTF-8, LF, sorted compact extraction JSON and organizer order. [English replay guide](../focused-replay-en.md) · [Guía en español](../focused-replay-es.md)

Each replay takes the archived first-stage checkpoint bytes as an input. Original checkpoints include generation counters and timing. Independent equality for a newly inferred candidate requires a completed run and comparison with the audited candidate’s bytes. The original baseline reconstruction, the focused CPU smoke tests and a genuine fresh candidate comparison measure different operations. The production registry receipt records 120 passing CPU tests in Azure build `dtkg`. The earlier offline replay source passed 16 synthetic tests with a model substitute. [Offline replay verification](../focused-replay-cpu-proof.json)

The separately registered recovery reuses this inference method for eleven original positions on shard 12. Its stored records have their own worker, grant and journal commitments. [Recovery source, receipt format and replay procedure](zero/README.md)

## Rebuild the audited CSV from frozen native results

For the primary archive format, the production packager freezes each accepted native row together with its original PDF and checkpoint hashes. Given that format's authenticated final audit and archive, the command below rechecks all 208 accepted records and writes the 200 physical test rows. It also checks recovery recorded within the primary format. A separately registered shard-12 recovery requires the distinct mixed-archive verification described in the recovery guide. [Primary archive format](packaging/README.md) · [Shard-12 recovery](zero/README.md)

```sh
python3 -I -B "$PRODUCTION/packaging/repack.py" --archive "$PRIVATE_ARCHIVE" \
  --template "$DATA/submission.csv" --audit-sha256 "$FINAL_AUDIT_SHA" \
  --csv-sha256 "$FINAL_CSV_SHA" --output "$NEW_PRIVATE_CSV"
```

Azure CPU builds `dtms` and `dtmt` each passed all 19 tests. The final build reconstructed the 30,169-byte production worker ZIP exactly. It verified the five restored file hashes, seven static prompts and 19 source files in the original OCI. It used no organizer documents or native model calls. [Source verification receipt](source-verification.json)
