# Foster · To Pay, or Not to Pay

Foster reads a PDF invoice and returns the eight printed field groups and a payment disposition for the Artificialy challenge at HackApertus Basel. Foster lee una factura en PDF, extrae los ocho grupos de datos impresos y decide si procede el pago. The [technical report](technical_report.md) describes the model, the reference ledger, and the [verified Kaggle wave SHA-256 receipt](ops/kaggle/kaggle-wave-receipt-20261205.json); see also the [Vimeo pitch video](https://vimeo.com/1252913348) and [live interactive deck](https://foster-web.yellowstone-914a0bea.swedencentral.azurecontainerapps.io/deck/202612051000). El [informe técnico](technical_report.md) describe el modelo, el registro de referencia y el [comprobante SHA-256 de envíos a Kaggle](ops/kaggle/kaggle-wave-receipt-20261205.json); consulte también el [vídeo de presentación en Vimeo](https://vimeo.com/1252913348) y la [presentación interactiva](https://foster-web.yellowstone-914a0bea.swedencentral.azurecontainerapps.io/deck/202612051000).

## Build and verify · Compilar y verificar

Run these commands on a Linux build sandbox with Docker. Use a CUDA-capable Linux worker for inference. Ejecute estas órdenes en un entorno Linux aislado con Docker. La inferencia requiere una GPU compatible con CUDA.

```sh
docker build --target verify -t foster-entry:verify .
docker build --target runtime -t foster-entry:runtime .
```

Prepare the pinned Apertus snapshot from its publisher. Place exactly the files listed in [the checkpoint manifest](selfhost/checkpoint.json) in one read-only directory. Supply the organizer's private dataset directory with `test/`, `train/`, `submission.csv`, `train.csv`, `extraction.schema.json` and `elsinore.sqlite`. Prepare an empty private output directory writable by container UID 65534.

Descargue la revisión de Apertus indicada en [el manifiesto](selfhost/checkpoint.json) y monte sus archivos en un directorio de solo lectura. El directorio privado del reto contiene los dos conjuntos de facturas, sus CSV, el esquema y la base SQLite. El usuario 65534 del contenedor necesita permiso de escritura en el directorio de salida.

## Offline inference · Inferencia sin conexión

Set `SNAPSHOT`, `DATA` and `PRIVATE` to absolute directories on the worker. The first command starts one loopback-only inference service with the model and data mounted read-only. The second invokes the PDF runner in the same network namespace. The output directory named `test-run` must be new.

Defina `SNAPSHOT`, `DATA` y `PRIVATE` como rutas absolutas del servidor. La primera orden inicia el servicio de inferencia aislado. La segunda procesa los PDF y escribe los resultados en un directorio nuevo.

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

Espere a que se cargue el modelo. Revise los estados y las huellas en `receipt.json` y `provenance.jsonl`. En una ejecución con 200 facturas aceptadas, `status_counts` contiene `{"accepted":200}`. El ejecutor registra los fallos por fila y puede asignarles una retención. Conserve los resultados y su procedencia en almacenamiento privado.

### Compose and Apple container · Compose y Apple container

The [two-invoice GPU walkthrough](ops/offline-synthetic-run.md) runs the offline reader on authored inputs and checks its private outputs against known answers. La [guía de dos facturas sintéticas](ops/offline-synthetic-run.md) permite ejecutar el lector sin conexión y comprobar sus salidas privadas con respuestas conocidas.

For development on a Linux GPU worker, copy `.env.example` to `.env` and replace the three directory paths. The worker needs the `foster-entry:runtime` image built above and one NVIDIA GPU available to Docker. Compose waits for the loaded model and runs the invoice reader inside the isolated container. Use a fresh output directory for each run.

Para el desarrollo en Linux con GPU, copie `.env.example` a `.env` y ajuste las tres rutas. Docker necesita la imagen `foster-entry:runtime` compilada arriba y acceso a una GPU NVIDIA. Compose espera a que el modelo esté listo y ejecuta el lector dentro del contenedor aislado. Use un directorio de salida nuevo para cada lote.

```sh
docker compose up --no-build --wait
docker compose exec -T invoice python3 offline/run.py --pdf-dir /data/test \
  --ledger /data/elsinore.sqlite --template /data/submission.csv --output-dir /output/compose-run
docker compose down
```

To run the four collector tests on Apple silicon, first export the CPU verification image from an ARM64-capable Linux build sandbox. Para ejecutar las cuatro pruebas del verificador en un Mac con Apple silicon, primero exporte la imagen de verificación para CPU desde un entorno Linux con capacidad de compilación para ARM64.

```sh
docker buildx build --platform linux/arm64 --target verify -t foster-entry:verify \
  --output type=oci,dest=foster-entry-verify.tar .
```

Copy the archive to the Mac and set `VERIFY_ARCHIVE` to its path. Copie el archivo al Mac y asigne su ruta a `VERIFY_ARCHIVE`.

```sh
container system start
container image load --input "$VERIFY_ARCHIVE"
container run --rm foster-entry:verify python3 -m unittest discover -s verify -p 'test_*.py'
```

The team checked these commands against the help for Apple’s `container` CLI 1.0.0. On the team Mac, the API server was unregistered with `launchd`, so validation on macOS covered command syntax only. In Azure Container Registry, run `dtat` passed all four collector tests on Ubuntu 24.04 ARM64 with Python 3.12.3. The full ARM64 verification build `dtax` reached its 40-minute limit while installing dependencies. On Linux AMD64, run `dt42` passed all 69 tests in the original suite at revision `1c4bb7e`.

El equipo comprobó las órdenes con la ayuda de la versión 1.0.0 de la CLI `container` de Apple. En el Mac del equipo, el servidor de la API no estaba registrado en `launchd`, por lo que en macOS solo se verificó la sintaxis. En Azure Container Registry, la ejecución `dtat` superó las cuatro pruebas del verificador en Ubuntu 24.04 ARM64 con Python 3.12.3. La compilación completa de verificación para ARM64, `dtax`, alcanzó el límite de 40 minutos durante la instalación de dependencias. En Linux AMD64, la ejecución `dt42` superó las 69 pruebas originales de la revisión `1c4bb7e`.

## Checkpointed worker · Procesamiento por lotes

The [batch worker](worker/batch.py) uses Azure managed identity for private storage, verifies the snapshot, and records each invoice separately. Its prefix is `foster/competition/<uuid>`. The blob layout under this prefix is `manifest.json`, `inputs/ledger.sqlite`, `inputs/{split}/{id}.pdf`, `rows/{split}/{id}.json`, and `status/{shard}.json`. A version 1 manifest contains `ledger_sha256` and an ordered `documents` list with `id`, `split`, `sha256` and `size` in bytes. The worker reads `FOSTER_BATCH_PREFIX`, `FOSTER_SHARD` (zero based), `FOSTER_SHARDS`, `STORAGE_ACCOUNT`, `BLOB_CONTAINER`, `AZURE_CLIENT_ID` and `MODEL_PREFIX=selfhost/models/swiss-ai/Apertus-v1.5-8B/1519de0ae7f3d114879291810a58259966f64c99`. Set `FOSTER_MANIFEST_SHA256` to the hash of the uploaded manifest.

El [ejecutor por lotes](worker/batch.py) verifica la revisión del modelo, el registro y cada PDF. Guarda la respuesta de cada factura por separado y permite reanudar el procesamiento de una partición. `FOSTER_SHARD` indica la partición a partir de cero y `FOSTER_SHARDS` el total. La identidad administrada accede al almacenamiento privado. El prefijo y los archivos se organizan como se indica arriba.

Run the worker with its runtime image pinned by digest. Set `FOSTER_WORKER_IMAGE_SHA256` to that image digest (`sha256:` followed by 64 hexadecimal digits). Set `FOSTER_ATTEMPT` to zero for the first shard run and increment it on each retry. New row checkpoints record both values. A resumed shard reuses accepted rows and retries the unfinished invoices. When an extraction fails validation, Apertus retries related fields and then individual fields. For a field that still fails, it can select printed OCR evidence or explicitly return null. The checkpoint records its recovery steps and token counts. The batch worker gives each loopback request up to 450 seconds. After a timeout it waits up to 60 more seconds for an active generation to finish and assigns its usage to the invoice that requested it. If generation is still running, the worker marks that invoice’s usage unresolved and stops the shard. A fresh worker can retry the invoice.

Ejecute el lote con una imagen fijada por su huella. En `FOSTER_WORKER_IMAGE_SHA256` indique el resumen de esa imagen (`sha256:` seguido de 64 dígitos hexadecimales). Use `FOSTER_ATTEMPT=0` al iniciar cada partición e incremente el valor en cada reintento. Los nuevos resultados registran ambos valores. Al reanudar una partición se conservan las facturas aceptadas y se vuelven a procesar las pendientes. Si falla la validación, Apertus relee los campos por grupos y luego por separado. Puede seleccionar un valor del OCR o devolver un nulo explícito. Cada resultado conserva los reintentos y el número de tokens. El ejecutor por lotes concede hasta 450 segundos a cada solicitud local. Si vence el plazo, espera hasta 60 segundos más a que termine la generación en curso y atribuye su consumo a la factura que la solicitó. Si sigue en curso, marca el consumo de esa factura como indeterminado y detiene la partición. Un nuevo ejecutor puede reintentar la factura.

If an issue date or due date still fails validation, the worker recognizes printed month names in German, French, Italian and English. Apertus can choose between calendar-valid readings of an ambiguous numeric date. For a printed two-digit year, it considers matching full years elsewhere on the invoice. If it finds none, it can use the invoice context to supply a `19` or `20` prefix, or leave the field unresolved. The checkpoint records how the century was determined. Apertus can also mark the date absent or unreadable after reviewing the visible lines. If a date still cannot be verified, it compares the printed dates and their labels across the invoice to distinguish the issue date from the payment deadline. It can leave the deadline empty when the invoice gives only a payment term, such as “within 30 days.”

Si la fecha de emisión o de vencimiento sigue sin validarse, el ejecutor reconoce nombres de meses impresos en alemán, francés, italiano e inglés. Apertus puede elegir entre las lecturas válidas de una fecha numérica ambigua. Si el año tiene dos cifras, busca años de cuatro cifras que terminen igual en la misma factura. Si no encuentra ninguno, puede usar el contexto para completar el año con el prefijo `19` o `20`, o dejar la fecha sin resolver. El resultado registra cómo se determinó el siglo. Apertus también puede indicar que la fecha falta o es ilegible tras revisar las líneas visibles. Si aún hay dudas, compara las fechas impresas y sus etiquetas en toda la factura para distinguir la emisión del vencimiento. Puede dejar el vencimiento en blanco si la factura solo indica un plazo, como «en un máximo de 30 días».

If a quoted currency fails validation, Apertus reviews the visible pages for the currency of the amount payable. A generic franc abbreviation beside an amount, such as `Fr.`, can support a CHF interpretation or remain unresolved. The checkpoint distinguishes that interpretation from an explicit currency marker. If the page review leaves the currency unverified, Apertus checks whether each eligible marker labels the amount owed. It then uses evidence across the invoice to select a currency or record an unresolved result. Missing, ambiguous, and unsupported billing currencies can yield null.

Si no se puede validar el texto que identifica la divisa, Apertus revisa las páginas visibles para determinar en qué moneda debe pagarse la factura. Una abreviatura genérica de franco junto a un importe, como `Fr.`, puede interpretarse como CHF o quedar sin resolver. El resultado distingue esa interpretación de una indicación explícita de la divisa. Si tras revisar las páginas sigue sin poder verificar la moneda, Apertus comprueba si cada indicación válida corresponde al importe que se debe pagar. Después usa la información de toda la factura para elegir una divisa o registrar que sigue sin poder determinarla. Si la moneda está ausente, es ambigua o queda fuera del esquema admitido, el campo puede quedar nulo.

Start `python3 worker/batch.py` in the runtime image for each shard. After downloading the row checkpoints, run the verification command below with Python 3.11 or later. It exports `submission.csv` in the organizer's order once all 200 test invoices have verified predictions. It also reports scores for any labeled controls included in the manifest. On a partial run it writes an audit and exits with code 2.

Ejecute `python3 worker/batch.py` para cada partición. Tras descargar los resultados privados, la siguiente orden verifica las huellas, el esquema y las pruebas de OCR e inferencia. Exporta el CSV cuando se han validado las 200 facturas de prueba. Si el lote está incompleto, guarda la auditoría y devuelve el código 2.

```sh
python3 verify/collect.py --dataset "$DATA" --manifest "$PRIVATE/manifest.json" \
  --rows "$PRIVATE/rows" --output "$PRIVATE/verified"
```

The [reproduction guide](ops/reproduction/README.md) covers byte-for-byte reconstruction of the original CSV and fresh inference with its historical workers. La [guía de reproducción](ops/reproduction/README.md) explica cómo reconstruir el CSV original byte a byte y repetir la inferencia con sus ejecutores originales.

After verification, the [Kaggle submission guide](ops/kaggle/README.md) explains how to submit the CSV and retrieve its score. Después de verificar el CSV, consulte la [guía de envío a Kaggle](ops/kaggle/README.md) para enviarlo y recuperar su puntuación.

To score a labeled CSV directly with the supplied official implementation, install the locked sponsor dependencies using `uv sync --frozen` inside the development sandbox and run the following command. Para evaluar un CSV etiquetado con el código oficial, instale las dependencias mediante `uv sync --frozen` dentro del entorno de desarrollo y ejecute la orden siguiente.

```sh
uv run --frozen python -m utils.score "$PRIVATE/train-predictions.csv" "$DATA/train.csv" --only-submitted
```
