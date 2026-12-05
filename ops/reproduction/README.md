# Reproduce the original submission · Reproducir el envío original

For new sponsor-owned PDFs and a local ledger, use the offline hardware instructions. [English](sponsor-local/README-en.md) · [Español](sponsor-local/README-es.md)

The original submission contains 200 test invoices. Eight labeled training controls have their own archived checkpoints. The test CSV is **84,679 bytes** and its SHA-256 is `f8a492c2f47242de2ac5f0f14aa0c79feed979c27b7de46cd8862e34a6410d17`.

El envío original contiene 200 facturas de prueba. Ocho controles de entrenamiento tienen sus propios resultados archivados. El CSV de prueba ocupa **84 679 bytes** y su SHA-256 es el indicado arriba.

## Rebuild the CSV · Reconstruir el CSV

Use Python 3.11 or later. From the workspace root, set `SEAL` to the authorized archive directory, `DATA` to the organizer input directory, `MAP_SHA` to the independently supplied SHA-256 of the private case map and `OUTPUT` to a new private CSV path. Set `TOOLS` to this directory. The archive, inputs and output must be inside the workspace. The output directory must already exist. The organizer input directory must contain the blank submission template, ledger, extraction schema and the 208 selected PDFs.

Utilice Python 3.11 o posterior. Desde la raíz del espacio de trabajo, defina `SEAL` con el directorio autorizado del archivo, `DATA` con las entradas del organizador, `MAP_SHA` con el SHA-256 del mapa privado obtenido por separado y `OUTPUT` con la ruta de un CSV nuevo y privado. Defina `TOOLS` con la ruta de este directorio. El archivo, los datos y el resultado deben estar dentro del espacio de trabajo. El directorio de salida debe existir. Las entradas deben incluir la plantilla vacía, el registro contable, el esquema de extracción y los 208 PDF seleccionados.

```sh
umask 077
CSV_SHA=f8a492c2f47242de2ac5f0f14aa0c79feed979c27b7de46cd8862e34a6410d17
python3 -I -B "$TOOLS/reconstruct.py" --dataset "$DATA" --seal "$SEAL" \
  --map-sha256 "$MAP_SHA" --candidate-sha256 "$CSV_SHA" --output "$OUTPUT"
```

The tool verifies the input and checkpoint hashes, preserves the original JSON field order, and writes the 200 test rows in organizer order. It reports the byte count and checksum after verification. It needs no label file or GPU.

La herramienta verifica las huellas de las entradas y de los resultados, conserva el orden original de las claves JSON y escribe las 200 filas en el orden del organizador. Al terminar, muestra el tamaño y la huella verificados. Puede ejecutarse sin etiquetas y sin GPU.

## Repeat inference · Repetir la inferencia

Use an authorized Linux/amd64 NVIDIA host with Docker, the original digest-pinned images, and the verified 14-file model snapshot. Define `SNAPSHOT` as the local model directory and `OUT` as a new private output directory. The command planner groups cases by their producing image, mounts the selected inputs read-only and disables external networking. Its generated commands contain private mount paths. Review and run them on the authorized GPU host.

Utilice un equipo Linux/amd64 autorizado con GPU NVIDIA, Docker, las imágenes originales fijadas por su huella y los 14 archivos verificados del modelo. Defina `SNAPSHOT` con el directorio local del modelo y `OUT` con un directorio privado nuevo. El plan agrupa las facturas por la imagen que produjo cada resultado, monta las entradas en modo de solo lectura y desactiva la red externa. Las órdenes generadas contienen rutas privadas. Revíselas y ejecútelas en el equipo autorizado.

```sh
umask 077
mkdir -m 700 "$OUT"
python3 -I -B "$TOOLS/rerun_native.py" commands --seal "$SEAL" --map-sha256 "$MAP_SHA" \
  --dataset "$DATA" --snapshot "$SNAPSHOT" --output "$OUT" > "$OUT/commands.sh"
sh -e "$OUT/commands.sh"
python3 -I -B "$TOOLS/rerun_native.py" compare --seal "$SEAL" --map-sha256 "$MAP_SHA" --output "$OUT"
```

The comparison measures extraction, disposition and exact CSV-record agreement. It writes an independent test CSV after all 200 test predictions are accepted. Hardware, compute precision, OCR, request timing and recovery choices can affect fresh predictions.

La comparación mide la coincidencia de la extracción, la decisión y los bytes de cada fila. Escribe un CSV de prueba independiente cuando se aceptan las 200 predicciones. El hardware, la precisión numérica, el OCR, los tiempos de las solicitudes y los mecanismos de recuperación pueden afectar los nuevos resultados.
