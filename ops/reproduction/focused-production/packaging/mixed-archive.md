# Mixed focused archive replay

The mixed format requires 197 accepted native checkpoints from 17 primary shards and 11 accepted replacements from shard 12. Given a completed archive, the replay validates all 208 against the authenticated final audit and writes the 200 test predictions in the organizer’s template order. The eight training controls contribute to the audit digest.

Use a private workspace containing the original organizer CSV template and the following files from the same run.

| Argument | Required input |
| --- | --- |
| `--primary` | Directory containing the original `plan.json`, `release.json` and `authorization.json` |
| `--merged` | Directory containing `candidate-audit.json`, `frozen.json` and native checkpoint files under `test/` and `train/` |
| `--registration` | Registered repair operation’s JSON file |
| `--audit-sha256` | Final mixed audit digest obtained independently from the release custodian |
| `--csv-sha256` | Optional independent digest of the finished CSV |

Run from the private workspace with Python 3.11 or later. Each input and the output must be under that workspace. Choose an output file outside the two input directories.

```sh
mkdir -p -m 700 rebuilt
python3 -I -B "$ENTRY/ops/reproduction/focused-production/packaging/repack_zero.py" \
  --primary archive/primary --merged archive/merged \
  --registration archive/repair/registration.json --template inputs/submission.csv \
  --audit-sha256 "$AUDIT_SHA256" --csv-sha256 "$CSV_SHA256" \
  --output rebuilt/submission.csv
```

The output gives row counts, the byte count and the SHA-256 of the verified CSV. This command reconstructs the archived bytes. Measuring a fresh native inference requires the model, documents and ledger described in the [focused production instructions](../README-en.md).

## Reconstrucción del archivo mixto

El formato mixto exige 197 predicciones nativas aceptadas de 17 particiones originales y 11 reemplazos aceptados de la partición 12. Una vez que el archivo está completo, el programa valida los 208 registros con la auditoría final y escribe las 200 predicciones de prueba en el orden de la plantilla del organizador. Los ocho controles de entrenamiento forman parte de la huella de auditoría.

Ejecute el comando anterior desde un espacio privado con Python 3.11 o posterior. Indique con `--primary` el directorio del plan, la versión y la autorización originales. Indique con `--merged` el directorio de la auditoría, el archivo sellado y los registros nativos `test/` y `train/`. Use la inscripción de la reparación en `--registration`, la plantilla original en `--template` y la huella de la auditoría obtenida por separado en `--audit-sha256`. Puede añadir la huella independiente del CSV con `--csv-sha256`.

Guarde la salida dentro del espacio privado y fuera de los dos directorios de entrada. El programa devuelve el número de registros, el tamaño en bytes y el SHA-256 del CSV reconstruido. Para volver a ejecutar la inferencia nativa, consulte las [instrucciones de producción](../README-es.md).
