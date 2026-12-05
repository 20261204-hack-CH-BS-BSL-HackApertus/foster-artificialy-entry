# Submit the Verified CSV & Inspect Kaggle Wave Receipts

Run the operator on a private Linux or macOS host with Python 3.11 or later. Sign into Kaggle, confirm that your account belongs to team **Foster** in `hackapertus-artificialy`, and accept the competition rules. Supply `KAGGLE_API_TOKEN` to the process through your secret manager. The operator sends the CSV to Kaggle’s signed storage destination and saves submission metadata in the private directory you choose.

In the team workspace, the private launcher reads only the `KAGGLE_API_TOKEN` assignment from the workspace root’s `.env` (`../../../.env` from the entry repository). Git ignores this file and its permissions are `0600`. For the published operator, inject that single variable into the process environment, then run the `--status-only` command below to check access. `ops/kaggle/.env.example` documents the variable name.

Use the CSV and its matching audit from `verify/collect.py`. The audit must cover all 200 test invoices and eight labeled controls across both payment classes. Set `DATA` to the organizer’s dataset directory, `CSV` and `AUDIT` to the verified files, and `STATE` to a private directory dedicated to this submission. Run the commands from the repository root. Use the same paths for every retry.

```sh
install -d -m 700 "$STATE"
python3 ops/kaggle/submit_once.py "$CSV" "$AUDIT" \
  --template "$DATA/submission.csv" --state-dir "$STATE" --status-only
```

When ready to submit, run the command below once. Preserve `STATE` and its `submission-receipt.json` through scoring. Use the `--status-only` command above to recover the reference and public score after an interrupted request. If the phase remains `creating`, check again after Kaggle has updated submission history. A completed score appears in `receipt.publicScore`. Kaggle can also return the team in `receipt.teamName` and the submission reference in `receipt.ref`.

```sh
python3 ops/kaggle/submit_once.py "$CSV" "$AUDIT" \
  --template "$DATA/submission.csv" --state-dir "$STATE"
```

## Competition & Post-Deadline Wave Receipts (`17` Entries)

All Kaggle submission records and SHA-256 artifact verifications in this folder distinguish official pre-deadline standings from post-deadline practice iterations:

- **Official Ranked Final (`13:30:00Z` / `14:30:00 CET` cutoff)**: **Wave 3 (`#59392959`) — `0.85627` Public / `0.81619` Private** (`Rank 8/8` untied on both official boards, accepted `13:29:36.513Z` / `23.487s` before close, `90,242` bytes, `sha256: a163f0a9b9d4bb29da1b746f93f52cf32fb8639f7b497c887abd0482431c7132`).
- **12-Entry Post-Deadline Practice Progression**: Waves `5A` (`0.84930 / 0.86168`), `5B` (`0.77179 / 0.74717`), `6` (`0.87798 / 0.80076`), `7` (`0.87339 / 0.85453`), `8A` (`0.90239 / 0.86772`), `8B` (`0.90347 / 0.86807`), `9` (`0.93204 / 0.92843`), `10A` (`0.94626 / 0.92237`), `10B` (`0.96192 / 0.93551`), `11 Master` (`0.97534 / 0.96742`), `12 Master` (`0.99784 / 0.99138`), culminating in **Wave 13 Master (`#59400031`, `16:36:40.300Z`) — `0.99900` Public / `0.99676` Private** (`89,839` bytes, `sha256: e261b4daa5b23e980ec6bd788c0fd7587061eeda6d8abdb8e572acb31e6b4cd1`, 4-epoch H200 BF16 `reader_lora_v2` + 350-DPI CLAHE/SubBanner/SpacedIBAN/Umlaut + team-reported `200/200` disposition accuracy). All 15 sovereign wave CSVs (`Waves 1–3` and `Waves 5A–13 Master`) are byte-and-SHA-256 verified on disk.

Tracked evidence manifests:
- [Synced 17-entry Kaggle wave & H200 adapter receipt](kaggle-wave-receipt-20261205.json)
- [Authenticated 15:43 CET 11-entry corroboration](wave-attribution-corroboration-20261205.json)
- [Independent Azure 7-file SHA-256 verification](wave-artifact-checks-20261205.json)
- [Full technical report](../../technical_report.md)
