# Rebuild an audited focused CSV / Reconstruir un CSV auditado

## English

Use `repack.py` after the production team has sealed all 208 native checkpoints and issued the final candidate audit. Obtain that audit’s SHA-256 through an authenticated, independent channel. The script already pins the focused production plan, release, worker, inference image, model revision, original manifest, ledger and schema.

`ARCHIVE` is the authorized private directory containing `release.json`, `plan.json`, `authorization.json`, `frozen.json`, `candidate-audit.json` and the final `frozen/train/` and `frozen/test/` row files. `TEMPLATE` is the original blank organizer CSV. Run from the private workspace root. Inputs and the directory for `OUTPUT` must be inside that workspace. Choose an output path outside the archive. Set `TOOLS` to this directory in the original checkout.

```sh
umask 077
python3 -I -B "$TOOLS/repack.py" --archive "$ARCHIVE" --template "$TEMPLATE" \
  --audit-sha256 "$AUDIT_SHA" --csv-sha256 "$CSV_SHA" --output "$OUTPUT"
```

The optional `--csv-sha256` verifies an additional digest supplied by the submission operator. The tool always compares its reconstructed CSV with the digest in the authenticated candidate audit. On success it reports the two case counts, byte length and SHA-256.

The tool verifies each archived row’s identity, plan position, shard, committed bytes, native decision and lookup hashes. It distinguishes retained primary rows from rows produced under a specific authorized recovery. It reconstructs the ordered checkpoint commitment and the separate commitment to eight control projections. The resulting CSV contains 200 test rows in organizer order, with sorted compact extraction JSON, UTF-8 and LF line endings.

The two files under `historical/` preserve the exact production packager and underlying CSV writer. In production these also consumed the previous checkpoints, original schema validator, live cloud freeze, and historical engineering receipts. The offline command uses the independently authenticated audit of those checks. It requires no cloud service, labels, model weights, PDFs or private reference CSV. To repeat GPU inference, use [the focused replay guide](../../focused-replay-en.md).

## Español

Utilice `repack.py` cuando el equipo haya sellado los 208 resultados nativos y emitido la auditoría final de la candidatura. Obtenga el SHA-256 de la auditoría por un canal independiente autenticado. El programa fija las huellas del plan, la publicación, el ejecutor, la imagen de inferencia, la revisión del modelo, el manifiesto original, el libro contable y el esquema de extracción.

`ARCHIVE` es el directorio privado autorizado con `release.json`, `plan.json`, `authorization.json`, `frozen.json`, `candidate-audit.json` y las filas finales en `frozen/train/` y `frozen/test/`. `TEMPLATE` es el CSV vacío del organizador. Ejecute la orden anterior desde la raíz del espacio de trabajo privado. Las entradas y el directorio de salida deben estar dentro del espacio de trabajo. Elija `OUTPUT` fuera del archivo original. Defina `TOOLS` con la ruta a este directorio de la copia de trabajo.

El parámetro opcional `--csv-sha256` comprueba una huella adicional facilitada por la persona responsable del envío. El programa compara siempre el archivo reconstruido con la huella de la auditoría autenticada y, cuando coincide, informa del número de casos de cada conjunto, el tamaño y el SHA-256.

La reconstrucción verifica la identidad, la posición en el plan, la partición, los bytes, la decisión nativa y la consulta contable de cada fila. Comprueba la autorización de las filas recuperadas y las dos huellas de la auditoría que resumen los resultados ordenados y los ocho controles. El CSV contiene los 200 casos de prueba en el orden oficial, con JSON compacto y claves ordenadas, codificación UTF-8 y finales de línea LF.

Los dos archivos en `historical/` conservan el empaquetador y el generador de CSV originales. La producción también examinó los resultados anteriores, validó el esquema y la congelación en la nube, y contrastó los controles de desarrollo. La orden anterior utiliza la auditoría autenticada de esas comprobaciones. Para repetir la inferencia en GPU, consulte [la guía de repetición](../../focused-replay-es.md).
