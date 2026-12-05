# Nine-field native invoice reader · Lector nativo de nueve campos

## English

The reader rerenders the original PDF into four OCR views. For each field it shows Apertus up to six printed values with their page, bounding boxes and neighboring lines. It also offers `ABSENT`, `UNREADABLE` and `CONFLICT`. Two ballots rotate the choices. To replace a prior value, both ballots must select the same printed value with a top-two logit margin of at least 0.35. The nine fields are supplier name, invoice number, issue date, due date, payment reference, creditor IBAN, subtotal, total and currency. Remaining fields retain their prior values. This command returns extraction and audit evidence. Payment forecasting runs separately.

Run from the entry repository root on Linux/amd64 with an NVIDIA Tesla T4. Supply the exact local snapshot of `swiss-ai/Apertus-v1.5-8B` at revision `1519de0ae7f3d114879291810a58259966f64c99`. The loader checks each file’s size and SHA-256 against the repository manifest, then loads in NF4 with double quantization and FP32 compute. The runtime image pins PyTorch 2.8.0 (CUDA 12.6), Transformers 5.24.0 and bitsandbytes 0.48.2. [Model manifest](../../../../selfhost/checkpoint.json) · [Runtime image](../../../../Dockerfile) · [Python package pins](../../../../worker/requirements.txt)

Set `INPUT_DIR`, `OUTPUT_DIR` and `SNAPSHOT_DIR` to absolute host directories. Place the source PDF in `invoice.pdf` and its existing native extraction checkpoint in `prior.json`. The checkpoint includes `pdf_sha256`, `model`, `revision` and the complete canonical `extraction`. If present, `status` must be `accepted`. The output directory must be writable by your user and the output name new. The private output includes actual OCR text, model logits, page boxes and source hashes. [Original checkpoint production and replay](../../../reproduction/README.md) · [Extraction schema](../../../../offline/adapter.py)

## Español

El lector renderiza el PDF original en cuatro vistas OCR. Para cada campo presenta a Apertus hasta seis valores impresos con página, recuadros y líneas cercanas. También ofrece `ABSENT`, `UNREADABLE` y `CONFLICT`. Dos votaciones alternan el orden de las opciones. Para sustituir un valor previo, ambas deben elegir el mismo valor impreso con una diferencia mínima de 0,35 entre las dos mejores puntuaciones. Los nueve campos son nombre del proveedor, número de factura, fechas de emisión y vencimiento, referencia de pago, IBAN del acreedor, subtotal, total y moneda. Conserva los demás campos. Este comando devuelve la extracción y sus evidencias. La decisión de pago se calcula por separado.

Ejecute el comando desde la raíz del repositorio en Linux/amd64 con una NVIDIA Tesla T4. Monte la copia local de `swiss-ai/Apertus-v1.5-8B` en la revisión `1519de0ae7f3d114879291810a58259966f64c99`. El cargador verifica el tamaño y SHA-256 de cada archivo antes de cargar el modelo en NF4 con doble cuantización y cálculo FP32. La imagen fija las versiones de PyTorch, Transformers y bitsandbytes. [Manifiesto del modelo](../../../../selfhost/checkpoint.json) · [Dependencias](../../../../worker/requirements.txt)

Asigne rutas absolutas a `INPUT_DIR`, `OUTPUT_DIR` y `SNAPSHOT_DIR`. En el directorio de entrada sitúe `invoice.pdf` y su extracción nativa previa `prior.json`. Esta última contiene `pdf_sha256`, `model`, `revision` y el objeto `extraction` completo. Si incluye `status`, su valor debe ser `accepted`. El directorio privado de salida debe permitir escritura y el nombre debe ser nuevo. La salida registra texto OCR, puntuaciones del modelo, recuadros y huellas del código. [Producción y reproducción de la extracción inicial](../../../reproduction/README.md) · [Esquema](../../../../offline/adapter.py)

```sh
docker build --target runtime -t foster-entry:layout-runtime .
docker run --rm --gpus all --network none --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$PWD/ops/experiments/printed-layout,target=/opt/foster/ops/experiments/printed-layout,readonly" \
  --mount "type=bind,source=$PWD/selfhost/checkpoint.json,target=/opt/foster/selfhost/checkpoint.json,readonly" \
  --mount "type=bind,source=$SNAPSHOT_DIR,target=/model,readonly" \
  --mount "type=bind,source=$INPUT_DIR,target=/in,readonly" \
  --mount "type=bind,source=$OUTPUT_DIR,target=/out" \
  foster-entry:layout-runtime python3 -B /opt/foster/ops/experiments/printed-layout/native/read_invoice.py \
  --pdf /in/invoice.pdf --baseline /in/prior.json --snapshot /model --output /out/broad.json
```

## Verification · Verificación

On eight previously examined training invoices, the source-identical selector and native forward implementation made 120 real Apertus calls over 90,848 input tokens. Weighted extraction rose from 0.614423 to 0.662500. Holding the original decisions fixed gave balanced accuracy 0.500 and product 0.331250. The model selected an explicit printed option in 26 of 72 fields and was correct in 23 of those selections. These measurements come from the original T4 run. The portable command’s separate Azure CPU check used a fictional PDF, real four-view OCR and eight deterministic test votes, including the two invoice-number ballots. It verified the visible number and its page box, kept the covered reference out of the output, and preserved the other fields. [Aggregate evidence and source hashes](provenance.json)

En ocho facturas de entrenamiento ya examinadas, el mismo código de selección e inferencia nativa hizo 120 llamadas reales a Apertus con 90.848 tokens de entrada. La extracción ponderada pasó de 0,614423 a 0,662500. Con las decisiones originales fijas, la exactitud equilibrada fue 0,500 y el producto 0,331250. El modelo eligió una opción impresa en 26 de 72 campos y acertó en 23. Estas medidas proceden de la ejecución original en T4. La prueba del comando portátil en una CPU de Azure utilizó un PDF ficticio, cuatro vistas OCR reales y ocho votos de prueba deterministas. Verificó el número visible y su recuadro, excluyó la referencia tapada y conservó los demás campos. [Evidencia agregada y huellas](provenance.json)

To repeat the fictional CPU test, run this command in the repository’s Linux OCR environment. Para repetir la prueba ficticia con CPU, ejecute este comando en el entorno Linux con OCR del repositorio.

```sh
python3 -B ops/experiments/printed-layout/native/test_workflow.py -v
```
