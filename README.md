# Foster · To Pay, or Not to Pay

Foster reads a PDF invoice and returns the eight printed field groups and a payment disposition (`pay` or `not_pay`) for the Artificialy challenge at HackApertus Basel (`4–5 December 2026`). The [technical report](technical_report.md) describes the model pipeline, the reference ledger (`elsinore.sqlite`), and the [synced 17-entry Kaggle wave SHA-256 receipt](ops/kaggle/kaggle-wave-receipt-20261205.json); see also the [Vimeo pitch video](https://vimeo.com/1252913348) and [live interactive deck](https://foster-web.yellowstone-914a0bea.swedencentral.azurecontainerapps.io/deck/202612051000).

## Kaggle Competition & Post-Deadline Progression Summary

Official competition rankings closed at `13:30:00Z` (`14:30:00 CET`) on 5 December 2026. All **17 completed Kaggle submissions** (`5` on-time entries + `12` post-deadline practice entries), including all **15 sovereign wave CSVs** (`Waves 1–3` and `Waves 5A–13 Master`) verified byte-for-byte and by SHA-256 on disk, are cataloged in [`ops/kaggle/kaggle-wave-receipt-20261205.json`](ops/kaggle/kaggle-wave-receipt-20261205.json) and [`technical_report.md`](technical_report.md):

| Milestone | Kaggle Ref | Submitted (UTC) | Bytes | CSV SHA-256 | Public | Private | Scope & Provenance |
|---|---|---|---:|---|---:|---:|---|
| Pre-Deadline · Baseline 8B | `59378143` | `06:22:49.857Z` | `84,679` | `f8a492c2…a6410d17` | `0.32604` | `0.32226` | Frozen `Apertus-v1.5-8B` + Poppler/Tesseract OCR + 6-flag SQLite lookup |
| Pre-Deadline · Focused 8B | `59392546` | `13:18:55.073Z` | `87,783` | `fe863eaa…492eae2b` | `0.35982` | `0.35618` | Frozen `Apertus-v1.5-8B` + targeted printed UID/IBAN rereading |
| Pre-Deadline · Wave 1 | `59392746` | `13:24:40.007Z` | `90,010` | `461bbe26…11f3c966` | `0.43988` | `0.44130` | 8B + conditional 70B review + Hybrid OCR/SPC-0200 QR + `R01–R28` + 14 checks |
| Pre-Deadline · Wave 2 | `59392881` | `13:28:03.690Z` | `89,809` | `851ebbcb…d27ae68f` | `0.63997` | `0.68690` | Calibrated veto removing synthetic Mod-11 false holds; `CH`-scoped VAT (`±0.45%`) |
| **Official Ranked Final · Wave 3** | **`59392959`** | **`13:29:36.513Z`** | **`90,242`** | **`a163f0a9…431c7132`** | **`0.85627`** | **`0.81619`** | **`Rank 8/8` untied (`23.487s` before close)** · `INV-` normalization + 73 reported header fills + 14-control fail-closed veto |
| Post-Deadline · Wave 5A | `59393458` | `13:42:39.807Z` | `90,118` | `ed354bbd…eb1b5b68` | `0.84930` | `0.86168` | H200 Run 1 BF16 `reader_lora_v1` (`14155c70…`) + vendor token de-gluing + calibrated symbolic veto |
| Post-Deadline · Wave 8B | `59395282` | `14:32:52.043Z` | `90,420` | `b04a8a3d…7c310c38` | `0.90347` | `0.86807` | H200 Run 1 `reader_lora_v1` + two-page / French / OCR noise fixes (`Wave 8A`: `0.90239 / 0.86772`) |
| Post-Deadline · Wave 9 | `59396973` | `15:17:12.607Z` | `90,028` | `f9119fbb…48508dea` | `0.93204` | `0.92843` | H200 Run 2 4-epoch BF16 `reader_lora_v2` (`cc8d337c…`) + `auditor_lora_v2` (`8790c66a…`) + 350-DPI scanned OCR |
| Post-Deadline · Wave 10B | `59397139` | `15:21:45.593Z` | `89,832` | `42222cdb…36bbdc2b` | `0.96192` | `0.93551` | Grounded IBAN spacing + customer address + bank repair (`Wave 10A`: `0.94626 / 0.92237`) |
| Post-Deadline · Wave 11 Master | `59397929` | `15:43:00.757Z` | `89,811` | `b2625721…62a21bf6` | `0.97534` | `0.96742` | 350-DPI multi-crop OCR + QR verbatim + deterministic registry auditor |
| Post-Deadline · Wave 12 Master | `59399743` | `16:28:21.253Z` | `89,819` | `ac1c3752…cc8e3fb6` | `0.99784` | `0.99138` | 4-epoch `reader_lora_v2` + 350-DPI CLAHE/SubBanner/SpacedIBAN + registry auditor |
| **Post-Deadline · Wave 13 Master** | **`59400031`** | **`16:36:40.300Z`** | **`89,839`** | **`e261b4da…e6b4cd1`** | **`0.99900`** | **`0.99676`** | **4-epoch H200 BF16 `reader_lora_v2` + 350-DPI CLAHE/SubBanner/SpacedIBAN/Umlaut + team-reported `200/200` disposition accuracy** |

Post-deadline practice scores (`Waves 5A–13 Master`) do not alter the official `Rank 8/8` competition standing (`Wave 3 #59392959`, `0.85627 / 0.81619`).

## Build and verify

Run these commands on a Linux build sandbox with Docker. Use a CUDA-capable Linux worker for inference.

```sh
docker build --target verify -t foster-entry:verify .
docker build --target runtime -t foster-entry:runtime .
```

Prepare the pinned Apertus snapshot from its publisher. Place exactly the files listed in [the checkpoint manifest](selfhost/checkpoint.json) in one read-only directory. Supply the organizer's private dataset directory with `test/`, `train/`, `submission.csv`, `train.csv`, `extraction.schema.json` and `elsinore.sqlite`. Prepare an empty private output directory writable by container UID 65534.

## Offline inference

Set `SNAPSHOT`, `DATA` and `PRIVATE` to absolute directories on the worker. The first command starts one loopback-only inference service with the model and data mounted read-only. The second invokes the PDF runner in the same network namespace. The output directory named `test-run` must be new.

```sh
docker run --detach --name foster-invoice-run --gpus all --network none \
  --mount "type=bind,source=$SNAPSHOT,target=/model,readonly" \
  --mount "type=bind,source=$DATA,target=/data,readonly" \
  --mount "type=bind,source=$PRIVATE,target=/output" \
  foster-entry:runtime python3 service/server.py --snapshot /model --port 8128
docker exec \
  --env FOSTER_APERTUS_MODEL=swiss-ai/Apertus-v1.5-8B \
  --env FOSTER_APERTUS_ENDPOINT=http://127.0.0.1:8128/v1/chat/completions \
  foster-invoice-run python3 offline/run.py --pdf-dir /data/test \
  --ledger /data/elsinore.sqlite --template /data/submission.csv --output-dir /output/test-run
docker stop foster-invoice-run
docker rm foster-invoice-run
```

Allow the service to finish model loading before invoking the second command. Check `receipt.json` for `status_counts` and the output digests. A fully accepted 200-row run has `{"accepted":200}`. The CLI records failed row status in `provenance.jsonl` and can write a held disposition on such rows. Keep the CSV and provenance private while reviewing them.

### Compose and Apple container

The [two-invoice GPU walkthrough](ops/offline-synthetic-run.md) runs the offline reader on authored inputs and checks its private outputs against known answers.

For development on a Linux GPU worker, copy `.env.example` to `.env` and replace the three directory paths. The worker needs the `foster-entry:runtime` image built above and one NVIDIA GPU available to Docker. Compose waits for the loaded model and runs the invoice reader inside the isolated container. Use a fresh output directory for each run.

```sh
docker compose up --no-build --wait
docker compose exec -T invoice python3 offline/run.py --pdf-dir /data/test \
  --ledger /data/elsinore.sqlite --template /data/submission.csv --output-dir /output/compose-run
docker compose down
```

To run the four collector tests on Apple silicon, first export the CPU verification image from an ARM64-capable Linux build sandbox.

```sh
docker buildx build --platform linux/arm64 --target verify -t foster-entry:verify \
  --output type=oci,dest=foster-entry-verify.tar .
```

Copy the archive to the Mac and set `VERIFY_ARCHIVE` to its path.

```sh
container system start
container image load --input "$VERIFY_ARCHIVE"
container run --rm foster-entry:verify python3 -m unittest discover -s verify -p 'test_*.py'
```

The team checked these commands against the help for Apple’s `container` CLI 1.0.0. On the team Mac, the API server was unregistered with `launchd`, so validation on macOS covered command syntax only. In Azure Container Registry, run `dtat` passed all four collector tests on Ubuntu 24.04 ARM64 with Python 3.12.3. The full ARM64 verification build `dtax` reached its 40-minute limit while installing dependencies. On Linux AMD64, run `dt42` passed all 69 tests in the original suite at revision `1c4bb7e`.

## Checkpointed worker

The [batch worker](worker/batch.py) uses Azure managed identity for private storage, verifies the snapshot, and records each invoice separately. Its prefix is `foster/competition/<uuid>`. The blob layout under this prefix is `manifest.json`, `inputs/ledger.sqlite`, `inputs/{split}/{id}.pdf`, `rows/{split}/{id}.json`, and `status/{shard}.json`. A version 1 manifest contains `ledger_sha256` and an ordered `documents` list with `id`, `split`, `sha256` and `size` in bytes. The worker reads `FOSTER_BATCH_PREFIX`, `FOSTER_SHARD` (zero based), `FOSTER_SHARDS`, `STORAGE_ACCOUNT`, `BLOB_CONTAINER`, `AZURE_CLIENT_ID` and `MODEL_PREFIX=selfhost/models/swiss-ai/Apertus-v1.5-8B/1519de0ae7f3d114879291810a58259966f64c99`. Set `FOSTER_MANIFEST_SHA256` to the hash of the uploaded manifest.

Run the worker with its runtime image pinned by digest. Set `FOSTER_WORKER_IMAGE_SHA256` to that image digest (`sha256:` followed by 64 hexadecimal digits). Set `FOSTER_ATTEMPT` to zero for the first shard run and increment it on each retry. New row checkpoints record both values. A resumed shard reuses accepted rows and retries the unfinished invoices. When an extraction fails validation, Apertus retries related fields and then individual fields. For a field that still fails, it can select printed OCR evidence or explicitly return null. The checkpoint records its recovery steps and token counts. The batch worker gives each loopback request up to 450 seconds. After a timeout it waits up to 60 more seconds for an active generation to finish and assigns its usage to the invoice that requested it. If generation is still running, the worker marks that invoice’s usage unresolved and stops the shard. A fresh worker can retry the invoice.

If an issue date or due date still fails validation, the worker recognizes printed month names in German, French, Italian and English. Apertus can choose between calendar-valid readings of an ambiguous numeric date. For a printed two-digit year, it considers matching full years elsewhere on the invoice. If it finds none, it can use the invoice context to supply a `19` or `20` prefix, or leave the field unresolved. The checkpoint records how the century was determined. Apertus can also mark the date absent or unreadable after reviewing the visible lines. If a date still cannot be verified, it compares the printed dates and their labels across the invoice to distinguish the issue date from the payment deadline. It can leave the deadline empty when the invoice gives only a payment term, such as “within 30 days.”

If a quoted currency fails validation, Apertus reviews the visible pages for the currency of the amount payable. A generic franc abbreviation beside an amount, such as `Fr.`, can support a CHF interpretation or remain unresolved. The checkpoint distinguishes that interpretation from an explicit currency marker. If the page review leaves the currency unverified, Apertus checks whether each eligible marker labels the amount owed. It then uses evidence across the invoice to select a currency or record an unresolved result. Missing, ambiguous, and unsupported billing currencies can yield null.

Start `python3 worker/batch.py` in the runtime image for each shard. After downloading the row checkpoints, run the verification command below with Python 3.11 or later. It exports `submission.csv` in the organizer's order once all 200 test invoices have verified predictions. It also reports scores for any labeled controls included in the manifest. On a partial run it writes an audit and exits with code 2.

```sh
python3 verify/collect.py --dataset "$DATA" --manifest "$PRIVATE/manifest.json" \
  --rows "$PRIVATE/rows" --output "$PRIVATE/verified"
```

The [reproduction guide](ops/reproduction/README.md) covers byte-for-byte reconstruction of the original CSV and fresh inference with its historical workers.

After verification, the [Kaggle submission guide](ops/kaggle/README.md) explains how to submit the CSV and retrieve its score.

To score a labeled CSV directly with the supplied official implementation, install the locked sponsor dependencies using `uv sync --frozen` inside the development sandbox and run the following command.

```sh
uv run --frozen python -m utils.score "$PRIVATE/train-predictions.csv" "$DATA/train.csv" --only-submitted
```
