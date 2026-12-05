# Run new sponsor invoices locally

Use this route to create an ordered CSV from your own PDFs and a local SQLite ledger. The first stage reads every PDF with Apertus 8B. An optional second stage keeps the extraction and asks raw Apertus 70B for a payment forecast. Both stages run inside Docker with external networking disabled. Use the forecasts for human review. On the historical 24-invoice panel, raw 70B marked all 3 payable invoices for payment and also marked 19 of the 21 holds for payment. [Historical 70B evaluation](../../../technical_report.md#historical-70b-decision-replays--ensayos-históricos-de-decisión-con-70b) · [Español](README-es.md)

To apply the trained Foster-One decision head to your invoices after the first stage, follow the [Foster-One offline instructions](foster-one-en.md).

## Historical entries and new inputs

| Question | Required inputs and command |
| --- | --- |
| Can I reconstruct the original submitted CSV? | At entry revision `0f4dd65a192861f1fa44c3d72a43fc54a368b90d3881fecd9101c2de6af5fb95`, `reconstruct.py` verifies the authorized original case map, its independently authenticated digest, archived results and organizer inputs. It reconstructs all 200 rows, 84,679 bytes, SHA-256 `f8a492c2f47242de2ac5f0f14aa0c79feed979c27b7de46cd8862e34a6410d17`. For fresh original inference, `rerun_native.py commands` requests each of the seven producing images as needed, the original PDFs and ledger, and the exact 8B weights. Run the generated commands and use `compare` to measure agreement. One separately rerun submitted row matched exactly. The recorded routing assigns historical cases only. [Original commands](../README.md) · [Native row receipt](../submitted-row-replay.json) |
| Can I repeat the historical focused candidate? | At entry revision `631b9468bd4fd56b058c1e661c231f1a29150bedecb3abe4f09a7a9551e316db`, `replay_focused.py commands` runs the focused inference on 200 test and eight development invoices using the private image, original PDFs and ledger, approved plan, verified 8B snapshot and original raw checkpoints. Those checkpoints bind timings and counters. `focused-production/packaging/repack.py` rebuilds audited CSV bytes from frozen results. The portable candidates CLI also runs focused or lean methods from the authorized baseline and scores labelled cohorts. [Native replay](../focused-replay-en.md) · [Archive packager](../focused-production/README-en.md) · [Run, collect and score at 08e034a5](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-artificialy-entry/blob/08e034a5feb13c3c75108a5315ad3bcce42b4f2085061bf2d9a0d8fc1e24dd0c/ops/candidates/README.md) |
| Can I repeat the historical raw 70B decisions? | Use the model repository's bilingual `FOCUSED200-REPLAY.md` at revision `698cf96b`. Its `bash replay.sh` invokes the frozen worker at `87ceb96e` and compares 200 decisions with the original seal. Obtain the authorized projected focused inputs, authenticated binding, original seal, 13-file snapshot and exact preloaded image. The 70B worker consumes the projected extraction and ledger flags. For new PDFs, start with the local 8B stage below. [Exact historical 70B replay](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-ai-apertus-70B-model/blob/698cf96bbf954218b4eb62aa74a031012b418f4fa61fb924d2ee14a4f95b52a2/operator/FOCUSED200-REPLAY.md) |

## Stage the runtime and your data

Use a clean, authorized source export of this repository at `d55be40b2ca8061c2d0aeed945bea0967beff0ee06e66d0743250f2a5013374a` for the focused 8B and optional raw 70B stages described below. Before disconnecting, build the runtime and stage the applicable checkpoint as regular files directly in its own directory. Both loaders validate the checkpoint inventory, file lengths and SHA-256 hashes. Images can also be transferred privately with `docker save` and `docker load`. The runtime needs no team Azure session. [Runtime Dockerfile](../../../Dockerfile) · [8B checkpoint manifest](../../../selfhost/checkpoint.json)

For the first stage, use an Ubuntu Linux/amd64 host with NVIDIA-enabled Docker, a Tesla T4 with 16 GiB VRAM, and capacity for the container's 8 CPUs and 56 GiB RAM limit. The 14-file snapshot is `swiss-ai/Apertus-v1.5-8B` at `1519de0ae7f3d114879291810a58259966f64c99`. Run as a non-root user with Docker access. Use distinct absolute paths without commas for private inputs, output and weights. Their contents must be readable by the invoking UID. Leave PDFs and the closed, checkpointed database unchanged during the run.

| Path under `SPONSOR_DATA` | Contents |
| --- | --- |
| `ids.csv` | UTF-8 CSV with one column named `id`. Supply 1–400 unique stable IDs in the desired CSV order. Each ID is `doc-` followed by exactly 12 lowercase hexadecimal digits. |
| `pdfs/` | One regular file named `<id>.pdf` per selected invoice, e.g. `doc-000000000001.pdf`. Maximum 32 MiB and 30 pages per PDF. |
| `ledger.sqlite` | A standalone SQLite file up to 64 MiB. Provide `vendors(vendor_key,name,uid,iban)`, `blacklist(name,uid,iban)` and `paid_invoices(vendor_key,invoice_number,paid_on)`. Use matching vendor keys and ISO dates in `paid_on`. Empty tables are supported. [Ledger reader](../../../offline/ledger.py) |

Alternatively, set `SPONSOR_MANIFEST=submission.csv` and supply a blank organizer-format `submission.csv` with the exact header `id,extraction,disposition`, 200 distinct IDs, both prediction cells empty and exact PDF filename coverage. Omit labels from both input formats.

```sh
export ENTRY=/absolute/path/to/foster-artificialy-entry
export FOSTER_IMAGE=foster-sponsor-entry:local
docker build --platform linux/amd64 --target runtime -t "$FOSTER_IMAGE" "$ENTRY"

export SPONSOR_DATA=/absolute/path/to/private-inputs
export SPONSOR_OUTPUT=/absolute/path/to/new-private-output
export SPONSOR_SNAPSHOT=/absolute/path/to/apertus-8b-snapshot
install -d -m 700 "$SPONSOR_OUTPUT"
bash "$ENTRY/ops/reproduction/sponsor-local/sponsor-run.sh" focused8
```

A single warm 8B model performs a fresh R8-style first extraction for every document. The archived focused reader rereads the visible PDF for missing issuer UID and creditor IBAN, then recomputes ledger evidence and requests a fresh 8B disposition. The container mounts inputs read-only. On success, `$SPONSOR_OUTPUT/focused/result/` contains `predictions.csv`, `records.jsonl` and `receipt.json`. The CSV preserves manifest order. The private per-case records bind PDFs, extractions and ledger evidence by hash. The receipt records accepted and total row counts and both output hashes. An incomplete batch publishes no final directory. Choose a new output directory for another run. [8B entrypoint](sponsor_batch.py) · [Native focused pipeline](focused.py)

## Optional raw 70B forecast

Use Ubuntu Linux/amd64 with 24 available CPU threads and native `avx512_bf16` or `amx_bf16` instructions. The historical host had 384 GiB RAM. Its 13-file `swiss-ai/Apertus-v1.5-70B` snapshot at `b212ebf8758bcd8200cc26b83a3f14759a94aa56` occupies 144,644,997,492 bytes. Export the following five files from the team's authorized model repository. The adapter independently checks each file's SHA-256.

```sh
export MODEL_REPO=/absolute/path/to/foster-ai-apertus-70B-model
export SPONSOR_70B_SOURCE=/absolute/path/to/new-private-70b-source
install -d -m 700 "$SPONSOR_70B_SOURCE"
git -C "$MODEL_REPO" archive 87ceb96ead6e67f059b17416b0d7fc2c673abb98e49b44fd7823282fc572ec1b \
  model.py decision_batch.py decision_inputs.py decision_protocol.json checkpoint.json \
  | tar -x -C "$SPONSOR_70B_SOURCE"
export SPONSOR_SNAPSHOT=/absolute/path/to/apertus-70b-snapshot
bash "$ENTRY/ops/reproduction/sponsor-local/sponsor-run.sh" raw70
```

On a second host, preload the image, set the same `ENTRY`, `FOSTER_IMAGE`, `SPONSOR_DATA` and `SPONSOR_OUTPUT` variables to the corresponding local paths, and privately transfer the same PDFs, ledger and `focused/result/` directory. Set `SPONSOR_FOCUSED_RECEIPT_SHA` to the SHA-256 of the first-stage `receipt.json` obtained independently from the producing host. The adapter verifies the receipt, PDF/CSV/record hashes and recomputed ledger evidence before loading weights. It runs the frozen native `generate_one` once per invoice, constrained to Y (1089) or N (1078). Only the CSV disposition may change. The resulting `raw70/result/` directory contains `predictions.csv`, private per-row `records.jsonl` and an aggregate `receipt.json` with source, protocol and output hashes. For an authorized labelled cohort, use the existing candidate scorer with your private predictions and reference CSV. [70B entrypoint](decision70.py) · [Official scoring instructions](../../candidates/README.md)

## Verification scope

The managed T4 run on one registered fictional invoice matched 14 of 15 fields and made the correct ledger decision. Read the [per-field evidence and procedure for your T4](native-check/README-en.md).

Azure CPU build `dtn2` passed 23 of 23 fictional tests on Ubuntu 24.04. The run verified 47 source files and exercised both Python entry points and three Docker launch configurations. The tests made eight loopback connections, invoked the Poppler renderer five times, invoked Tesseract 12 times and opened SQLite 54 times. Docker launch arguments were recorded using a substitute. The tests used model substitutes and loaded no native weights. [Aggregate verification receipt](qa-receipt.json)

A native end-to-end score on a fresh sponsor corpus requires running the commands above on the specified hardware and comparing with independently labelled invoices. The original archive and original native-row receipts apply to their own historical inputs.
