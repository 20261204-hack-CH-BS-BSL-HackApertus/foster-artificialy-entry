# Forecast payment decisions on new invoices with Foster-One

The trained 4,097-parameter Foster-One head uses each invoice’s extracted fields and six checks against your SQLite ledger to propose `pay` or `not_pay` for human review. Run the `focused8` stage on 1–400 new PDFs first. Keep its output, source PDFs and ledger together. [First-stage setup](README-en.md) · [Español](foster-one-es.md)

## Prepare the code and weights

Set `ENTRY` to a clean checkout of entry revision `14872f90ee15a3bed4b5d5240b87e5d127f71e3456fb882b5b4ee4a6007e5cd3`. It contains both `foster_one.py` and the `foster-one` launcher mode. The earlier entry revision `d55be40b2ca8061c2d0aeed945bea0967beff0ee06e66d0743250f2a5013374a` can produce the first-stage results. Keep the same 14 regular files for `swiss-ai/Apertus-v1.5-8B` at revision `1519de0ae7f3d114879291810a58259966f64c99`. Use one NVIDIA Tesla T4 with 16 GiB VRAM on Ubuntu Linux/amd64. The container requests 8 CPUs and 56 GiB RAM.

On a connected machine with permission to read the private team Git and Hugging Face repositories, create two new private directories. The runtime checks the SHA-256 of each of the two source files and five Hub files. Stage regular files with the paths below.

```sh
export MODEL_REPO=/absolute/path/to/foster-ai-foster-one-model
export SPONSOR_HEAD_SOURCE=/absolute/path/to/head-source
export SPONSOR_HEAD_BUNDLE=/absolute/path/to/head-bundle
umask 077
mkdir -m 700 "$SPONSOR_HEAD_SOURCE" "$SPONSOR_HEAD_BUNDLE"
model_rev=d83f8ad32a53ef0aedd3f340412627b3445abda6a4320d233af4627428358e50
for name in candidate.py native.py; do
  git -C "$MODEL_REPO" show "$model_rev:ops/focused_head_probe/$name" > "$SPONSOR_HEAD_SOURCE/$name" || exit 1
done
hf download winsortf/foster-one predict.py adaptation.py nf4_runtime.py base-manifest.json \
  adapters/t4-nf4.safetensors --revision 1f28be7efe9697707d856f32a9e059b1c0295251 \
  --local-dir "$SPONSOR_HEAD_BUNDLE"
```

## Run and inspect the decisions

On the trusted machine that produced the focused results, record the SHA-256 of `$SPONSOR_OUTPUT/focused/result/receipt.json` using `sha256sum`. If you move the data to another machine, deliver this digest separately through an authenticated channel. On the T4 host, set `ENTRY`, `FOSTER_IMAGE`, `SPONSOR_DATA`, `SPONSOR_OUTPUT` and `SPONSOR_SNAPSHOT` as in the first stage, and set the two head directories to their local paths. Docker disables external networking. Inference needs only the staged files.

```sh
printf '%s\n' 'Paste the 64-character SHA-256 recorded on the producing host, then press Enter.'
read -r SPONSOR_FOCUSED_RECEIPT_SHA
export SPONSOR_FOCUSED_RECEIPT_SHA
bash "$ENTRY/ops/reproduction/sponsor-local/sponsor-run.sh" foster-one
```

The runner verifies the first-stage receipt, hashes the CSV, per-invoice records, PDFs and ledger, and recomputes each invoice’s ledger checks. It makes one native forward pass per invoice. Under `$SPONSOR_OUTPUT/foster-one/result/`, `predictions.csv` preserves the input order and exact extraction bytes and writes the adapted decision in the last column. Private `records.jsonl` links each ID to the PDF, extraction, checks and prompt by hash and records both base and adapted decisions. `receipt.json` records the model and adapter revisions, input receipt digest, row count and output hashes. [Runner](foster_one.py)

An Ubuntu 24.04 CPU run passed all 25 checks using fictional invoices. Eight exercised this route, four covered first-stage extraction, and 13 covered the raw 70B decision route. The tests used a model stand-in and recorded zero native predictions. [CPU verification receipt](foster-one-qa.json)

On 24 previously examined invoices, the trained head correctly approved 2 of 3 payable invoices and falsely approved 1 of 21 requiring a hold. On eight previously examined corrected invoices, it correctly approved 2 of 4 payable invoices and falsely approved 1 of 4 requiring a hold. Performance on new sponsor invoices still requires native execution and independently labeled examples. [Historical comparison](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-ai-foster-one-model/blob/d83f8ad32a53ef0aedd3f340412627b3445abda6a4320d233af4627428358e50/ops/focused_head_probe/results.md)
