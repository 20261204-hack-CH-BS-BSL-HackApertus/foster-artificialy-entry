# Restore the focused inference source

The source inventory identifies the exact five Python modules in the original focused inference image. The four modules under `evidence/` implement printed identifier recognition, ownership checks, cropped-page OCR and native model selection. The fifth module, `combined_run.py`, calls those modules and obtains a fresh native disposition using the ledger. Its original file also contains storage coordinates for an earlier private experiment. Use an authorized local copy of that file or extract it from the previously acquired image.

From the workspace root, set `TOOLS` to this directory and `IMAGE` to the full authorized repository name followed by `@sha256:cff8889fef6986a96ed040b6efafd3baf8fcd5f6d63573221637d98e25c4b85c`. Set `PRIVATE_OUTPUT` to a new directory inside an existing private workspace folder. The image command uses Linux/amd64, disables network access, reads one file and exits. It requires Docker and a local image. The file command requires only Python 3.9 or later.

```sh
umask 077
python3 -I -B "$TOOLS/materialize.py" --image "$IMAGE" --output "$PRIVATE_OUTPUT"
```

For an archived runner, use the following command with a new output path.

```sh
python3 -I -B "$TOOLS/materialize.py" --runner-file "$PRIVATE_RUNNER" --output "$PRIVATE_OUTPUT"
```

Both commands verify every source file and print the aggregate SHA-256 `f8868980172fea3867c943e221a28251f713bca2a648516bcfdd2340e2eac05f`. The materialized output includes the historically configured runner and belongs in private storage. The original image’s pinned model service, recovery adapter, ledger reader, OCR tools and language packs supply its dependencies. Source verification alone measures file identity. The parent directory documents how to repeat inference and compare predictions.
