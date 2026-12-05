# Two native invoice candidates · Dos candidatos nativos para facturas

Both methods start from the same sealed original extraction. Run one method to produce a private CSV with 200 test invoices in the organizer’s order. Each row contains a typed extraction and a fresh Apertus `pay` or `not_pay` forecast. The ledger supplies evidence for that forecast. All proposed extraction values come from the visible invoice.

Ambos métodos parten de la misma extracción original archivada. Cada método genera un CSV privado con las 200 facturas de prueba en el orden del organizador. Cada fila contiene una extracción con tipos validados y una nueva predicción de Apertus, `pay` o `not_pay`. El registro contable aporta evidencia para esa predicción. Los valores propuestos para la extracción proceden de la factura visible.

| Method · Método | Fields eligible to change · Campos que pueden cambiar | Acceptance · Criterio |
| --- | --- | --- |
| `focused` | Supplier UID · IDE del proveedor (`issuer.uid`), creditor IBAN · IBAN del acreedor (`payment.iban`) | Only empty fields. OCR reads each visible page in Tesseract modes 6 and 11. A second read of the relevant crop in mode 7 corroborates the printed characters. Apertus selects and confirms the supplier or creditor role. · Solo campos vacíos. El OCR lee la página en los modos 6 y 11 de Tesseract y vuelve a leer el recorte en modo 7. Apertus selecciona el valor y confirma su vinculación con el proveedor o acreedor. |
| `lean` | Same two, plus invoice number (`number`) and issue date (`issued_on`) · Los dos anteriores, más el número de factura y la fecha de emisión | For the two extra fields, OCR reads the full page twice and each column once. Both rotated option lists must select the same printed value with a margin of at least 0.35 each. · Para los dos campos adicionales, el OCR lee dos veces la página completa y una vez cada columna. Ambas votaciones deben elegir el mismo valor impreso con un margen mínimo de 0,35 en cada una. |

Each reader retains the prior value when its evidence falls short. The payment reference remains the original value. The focused program records QR status as unexamined. After merging eligible fields, each method independently recomputes `Ledger.flags` and calls the frozen `original-r8` policy. Its receipt binds the forecast to the final extraction and flags. The collector checks all other fields against the sealed checkpoint. [Focused evidence reader](../reproduction/focused-source/README-en.md) · [Two-ballot reader](../experiments/printed-layout/native/lean/README.md) · [Disposition](decision.py)

Cuando falta evidencia, cada lector conserva el valor previo. La referencia de pago conserva el valor original. El programa de dos campos registra el QR como no examinado. Tras incorporar los campos admitidos, cada método recalcula por separado `Ledger.flags` y ejecuta la política `original-r8`. El comprobante vincula la decisión con la extracción y las señales contables finales. El recolector contrasta los demás campos con el archivo original. [Lector de evidencia](../reproduction/focused-source/README-es.md) · [Doble votación](../experiments/printed-layout/native/lean/README.md) · [Decisión](decision.py)

## Run · Ejecución

Use an authorized Linux/amd64 host with a Tesla T4 and NVIDIA-enabled Docker. Set the following host variables to absolute paths. `ENTRY_SRC` is a source-only copy of the private entry repository at the verified revision. `DATA` contains the organizer’s blank `submission.csv`, schema, SQLite ledger and the 208 selected PDFs under `train/` and `test/`. `SEAL` contains the authenticated original `case-map.json` and digest-named `objects/`. Obtain `MAP_SHA` independently from the custodian. `SNAPSHOT` contains the 14 pinned Apertus files. `OUT` is an existing writable private output directory. The team can provide authorized judges with the private archive and trusted digests. [Original archive and inputs](../reproduction/README.md) · [Model manifest](../../selfhost/checkpoint.json)

Utilice un equipo Linux/amd64 autorizado con una Tesla T4 y Docker con acceso a NVIDIA. Asigne rutas absolutas a las variables del equipo. `ENTRY_SRC` es una copia del código de la revisión verificada del repositorio privado. `DATA` contiene la plantilla vacía `submission.csv`, el esquema, el registro SQLite y los 208 PDF seleccionados bajo `train/` y `test/`. `SEAL` contiene `case-map.json` y los archivos de `objects/` nombrados por su huella. Obtenga `MAP_SHA` por separado del custodio. `SNAPSHOT` contiene los 14 archivos verificados de Apertus. `OUT` es un directorio privado existente con permiso de escritura. El equipo puede facilitar el archivo y sus huellas de confianza al jurado autorizado. [Archivo y entradas originales](../reproduction/README.md) · [Manifiesto del modelo](../../selfhost/checkpoint.json)

Build the runtime from the source export, then start the offline shell. The model loader checks the pinned revision, T4, NF4 double quantization and FP32 compute. The image includes Poppler and Tesseract with German, French, Italian and English. · Compile la imagen desde la copia del código y abra la consola sin acceso a la red externa. El cargador verifica la revisión, la T4, la doble cuantificación NF4 y el cálculo en FP32. La imagen incluye Poppler y Tesseract con alemán, francés, italiano e inglés. [Dockerfile](../../Dockerfile) · [Package pins · Versiones](../../worker/requirements.txt)

```sh
docker build --platform linux/amd64 --target runtime -t foster-candidates:runtime "$ENTRY_SRC"
docker run --rm -it --platform linux/amd64 --gpus device=0 --network none --read-only \
  --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,nosuid,nodev,size=4g,mode=1777 \
  --mount "type=bind,src=$ENTRY_SRC,dst=/entry,readonly" \
  --mount "type=bind,src=$DATA,dst=/work/data,readonly" \
  --mount "type=bind,src=$SEAL,dst=/work/seal,readonly" \
  --mount "type=bind,src=$SNAPSHOT,dst=/model,readonly" \
  --mount "type=bind,src=$OUT,dst=/work/out" \
  --workdir /work --env "MAP_SHA=$MAP_SHA" --env PYTHONPATH=/entry:/opt/selfhost \
  foster-candidates:runtime /bin/bash
```

Inside the container, choose `focused` or `lean`. The source command verifies the 208 original checkpoints and reproduces the original submission digest before writing the 200-row method manifest. Capture its printed `sources_sha256`. In the commands below, `sha256sum` reads that same freshly verified file. Use the independently recorded value when transferring or resuming a run. · Dentro del contenedor, elija `focused` o `lean`. El primer comando verifica los 208 resultados originales y reproduce la huella del envío original antes de escribir el manifiesto de 200 filas. Anote su salida `sources_sha256`. Aquí `sha256sum` lee el archivo recién verificado. Para transferir o reanudar una ejecución, use el valor registrado de forma independiente.

```sh
set -eu
umask 077
METHOD=focused
BASE=/work/out/$METHOD
mkdir -p -m 700 "$BASE/receipts"
python3 -I -B /entry/ops/candidates/run.py sources --method "$METHOD" \
  --dataset /work/data --seal /work/seal --map-sha256 "$MAP_SHA" --output "$BASE/sources.json"
SRC_SHA=$(sha256sum "$BASE/sources.json" | cut -d' ' -f1)
python3 -I -B /entry/ops/candidates/run.py native --method "$METHOD" \
  --dataset /work/data --baseline-objects /work/seal/objects --snapshot /model \
  --sources "$BASE/sources.json" --sources-sha256 "$SRC_SHA" --receipts "$BASE/receipts"
python3 -B -m ops.candidates.collect export --method "$METHOD" \
  --template /work/data/submission.csv --schema /work/data/extraction.schema.json \
  --ledger /work/data/elsinore.sqlite --baseline-objects /work/seal/objects \
  --sources "$BASE/sources.json" --sources-sha256 "$SRC_SHA" --receipts "$BASE/receipts" \
  --output "$BASE/candidate.csv"
```

For a partial run, repeat `--position N` on the native command for each desired zero-based organizer position. Rerunning validates existing receipts and processes the missing positions. Export requires all 200. Keep the printed `receipts_sha256` and `submission_sha256` with the controlled-run record. Pass `--expected-receipts-sha256` on subsequent exports to check an independently archived receipt set. Repeat the commands from `METHOD=lean` for the second CSV. · Para ejecutar una parte del conjunto, añada `--position N` por cada posición deseada, contada desde cero. Al reanudar, el programa valida los comprobantes existentes y procesa los pendientes. La exportación exige los 200. Conserve `receipts_sha256` y `submission_sha256` con el registro de la ejecución. En exportaciones posteriores, pase `--expected-receipts-sha256` para contrastar el conjunto archivado de manera independiente. Para el segundo CSV repita los comandos con `METHOD=lean`.

## Historical replay · Reproducción de archivos históricos

For the historical **focused 200**, use the exact archived image, approved plan and physical-CSV comparator. For the historical **joint 200**, `replay.py` takes an independently pinned archive index, trusted Ed25519 signer and digest-named receipt objects. The signed approval determines the cohort. Its **37-invoice confirmation** can also reproduce a separately authorized focused comparator via `--focused-output`. The command below checks a completed joint-200 archive and an independently supplied CSV digest. · Para las **200 facturas del método focused** histórico, use la imagen y el plan archivados y la comparación del CSV byte a byte. Para las **200 del método combinado**, `replay.py` solicita el índice del archivo con su huella independiente, la huella de la clave Ed25519 y los comprobantes nombrados por sus huellas. La autorización firmada determina el conjunto. En la **confirmación de 37 facturas**, `--focused-output` permite reproducir también el comparador de dos campos cuando se haya autorizado. El comando comprueba un archivo combinado completo y una huella independiente del CSV. [Focused replay](../reproduction/focused-replay-en.md) · [Reproducción focused](../reproduction/focused-replay-es.md) · [Archive reader · Lector](replay.py)

Mount the authorized archive read-only at `/work/archive` when opening the container. Set `INDEX` and `OBJECTS` to the mounted index file and objects directory. Supply `INDEX_SHA`, `SIGNER_SHA` and `TRUSTED_CSV_SHA` from the independent custody record. · Al abrir el contenedor, monte el archivo autorizado en `/work/archive` en modo de solo lectura. Asigne a `INDEX` y `OBJECTS` las rutas del índice y del directorio de objetos montados. Obtenga `INDEX_SHA`, `SIGNER_SHA` y `TRUSTED_CSV_SHA` del registro de custodia independiente.

```sh
python3 -B -m ops.candidates.replay --index "$INDEX" --index-sha256 "$INDEX_SHA" \
  --signer-sha256 "$SIGNER_SHA" --objects "$OBJECTS" --ledger /work/data/elsinore.sqlite \
  --schema /work/data/extraction.schema.json --template /work/data/submission.csv \
  --output /work/out/joint-archive.csv --reference-sha256 "$TRUSTED_CSV_SHA"
```

## Scores · Puntuaciones

Azure CPU verification used one fictional printed PDF and one SQLite ledger. Eight simulated identifier choices and four simulated number/date ballots went through the real OCR, crop and ledger code. The two methods produced different paid-before-issue flags and separate simulated forecasts. A tie restored all four prior fields. Separate tests assembled 200 fictional rows per method in organizer order and rejected them in release mode. The archive test reproduced 37 fictional signed pairs and a 200-row joint CSV, and rejected six altered inputs. These tests used zero native model calls. [Test counts and receipt digests](provenance.json)

La verificación en CPU de Azure utilizó una factura ficticia impresa y un registro SQLite. Ocho elecciones simuladas de identificadores y cuatro votaciones simuladas sobre número y fecha recorrieron el OCR, la lectura de recortes y las consultas contables reales. Cada método obtuvo su propia señal de pago previo a la emisión y su propia predicción simulada. El empate restauró los cuatro campos anteriores. Otras pruebas ordenaron 200 filas ficticias por método según la plantilla y las rechazaron en el modo de entrega. La prueba del archivo reprodujo 37 pares ficticios firmados y un CSV combinado de 200 filas, y rechazó seis entradas alteradas. Se hicieron cero llamadas al modelo nativo. [Pruebas y huellas de verificación](provenance.json)

The scoring CLI also ran on two fictional invoices with known answers. One wrong invoice number and one false approval yielded weighted extraction 49/52, balanced accuracy 1/2 and product 49/104. · El comando de puntuación también se ejecutó con dos facturas ficticias de respuesta conocida. Un número de factura erróneo y una aprobación incorrecta dieron 49/52 en extracción, 1/2 en exactitud equilibrada y 49/104 como producto. [Scoring receipt · Comprobante](provenance.json)

One archived original submission row was rerun on a T4 in 122.455 seconds and matched its original CSV record byte for byte. The eight-invoice retrospective reused 32 measured native ballots for number and issue date. · Una fila del envío original se volvió a procesar en una T4 en 122,455 segundos y coincidió byte a byte con su fila original. El análisis retrospectivo de ocho facturas reutilizó 32 votaciones nativas medidas para el número y la fecha de emisión. [Original native rerun · Repetición nativa original](../reproduction/submitted-row-replay.json) · [Ballot evidence · Evidencia de las votaciones](../experiments/printed-layout/native/lean/provenance.json)

The official score multiplies weighted extraction by balanced accuracy for the two payment classes. Of the 26 extraction weight points, the focused pair covers five and the joint four cover nine. The original 200-row submission scored **0.32604** on the public leaderboard. On eight previously examined training PDFs, focused scored **0.66250 × 0.50000 = 0.33125**, with four false holds and zero false approvals. A retrospective combination of printed fields reached **0.68173 × 0.50000 = 0.34087** with the original holds fixed. Four of the eight invoices appeared in the historical evaluation and two other suppliers appeared in fitting data. Use the sealed 37-case result for a prospective comparison when a completed, authenticated record is available. A hidden-test leaderboard score comes from an official submission. [Organizer weights](../../utils/constants.py) · [Organizer metric](../../utils/metric.py) · [Evidence and verification](provenance.json)

La puntuación oficial multiplica la extracción ponderada por la exactitud equilibrada de las dos clases de pago. De los 26 puntos de ponderación de la extracción, los dos campos de `focused` suman cinco y los cuatro de `lean` suman nueve. El envío original de 200 filas obtuvo **0,32604** en la clasificación pública. En ocho PDF de entrenamiento examinados previamente, `focused` obtuvo **0,66250 × 0,50000 = 0,33125**, con cuatro retenciones erróneas y cero aprobaciones erróneas. Una combinación retrospectiva de los campos impresos alcanzó **0,68173 × 0,50000 = 0,34087** conservando las retenciones originales. Cuatro de las ocho facturas ya figuraban en la evaluación histórica y otros dos proveedores figuraban en los datos de ajuste. Para una comparación prospectiva, use el resultado de los 37 casos reservados cuando exista un registro completo y autenticado. La clasificación de prueba oculta procede de un envío oficial. [Pesos](../../utils/constants.py) · [Métrica](../../utils/metric.py) · [Evidencia y verificación](provenance.json)

To score an explicitly authorized, labeled cohort, mount the predictions and reference CSVs read-only and use the repository’s `verify` environment, which includes pandas and Pydantic. The command reports per-class error counts and aggregate scores. · Para puntuar un conjunto etiquetado y autorizado, monte los dos CSV en modo de solo lectura y use el entorno `verify` del repositorio, que incluye pandas y Pydantic. El comando devuelve los recuentos de errores por clase y las puntuaciones agregadas.

```sh
docker build --platform linux/amd64 --target verify -t foster-candidates:verify "$ENTRY_SRC"
docker run --rm --platform linux/amd64 --network none --read-only --workdir /entry \
  --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,nosuid,nodev,size=256m,mode=1777 \
  --mount "type=bind,src=$ENTRY_SRC,dst=/entry,readonly" \
  --mount "type=bind,src=$LABELED_CSV,dst=/labeled.csv,readonly" \
  --mount "type=bind,src=$PREDICTED_CSV,dst=/predictions.csv,readonly" \
  foster-candidates:verify python3 -B -m ops.candidates.collect score \
  --reference /labeled.csv --predictions /predictions.csv
```
