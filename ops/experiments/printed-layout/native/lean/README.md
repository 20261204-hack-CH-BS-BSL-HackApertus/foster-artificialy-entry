# Two-field Apertus reader · Lector de dos campos con Apertus

## English

This reader asks the pinned Apertus 8B model to reread the printed invoice number and issue date. It captures the full page and columns, keeps up to six printed alternatives per field, and rotates all options, including the three reasons to abstain. It replaces a field only when both orders choose the same printed value and both margins reach 0.35. Other extraction fields retain their prior values. The output contains private OCR text, original page positions and model scores. Payment forecasting is a separate step.

Use the same local checkpoint, Tesla T4 runtime and private, PDF-bound baseline described in the [nine-field reader instructions](../README.md). From the entry repository root, with the model and input files already mounted, run the following command. Use an existing private output directory and a new output filename.

## Español

Este lector pide al modelo Apertus 8B fijado que relea el número de factura y la fecha de emisión impresos. Examina la página completa y sus columnas, presenta hasta seis candidatos impresos por campo y rota todas las opciones, incluidas las tres razones para abstenerse. Sustituye un campo solo si ambos órdenes eligen el mismo valor impreso y los dos márgenes alcanzan 0,35. Conserva los demás campos de la extracción previa. El archivo de salida contiene texto privado del OCR, posiciones en la página y puntuaciones del modelo. La decisión de pago requiere una etapa aparte.

Use el mismo modelo local, el entorno Tesla T4 y la extracción previa vinculada al PDF descritos en las [instrucciones del lector de nueve campos](../README.md). Ejecute el siguiente comando desde la raíz del repositorio con el modelo y los archivos ya montados. El directorio privado de salida debe existir y el nombre del archivo de salida debe ser nuevo.

```sh
python3 -B ops/experiments/printed-layout/native/lean/read_lean.py \
  --pdf /in/invoice.pdf --baseline /in/prior.json \
  --snapshot /model --output /out/lean-extraction.json
```

## Recorded comparison · Comparación registrada

The first retrospective evaluation reused 32 recorded model calls from eight previously examined training PDFs. It made no new model calls. With the original decisions held fixed, weighted extraction moved from **0.614423 to 0.633654** and the product from **0.307212 to 0.316827**. The decisions held all four payable and all four nonpayable invoices. The frozen two-field code uses the original candidate selection and prompt in its default `registered` geometry. The optional `role_geometry.py` proposal is available for separate research. The normal command runs one forward pass per ballot. [Aggregate provenance](provenance.json)

La primera evaluación retrospectiva reutilizó 32 inferencias registradas en ocho PDF de entrenamiento examinados anteriormente. No realizó inferencias nuevas. Al conservar las decisiones originales, la extracción ponderada pasó de **0,614423 a 0,633654** y el producto de **0,307212 a 0,316827**. El sistema retuvo las cuatro facturas pagaderas y las cuatro que requerían retención. La configuración `registered` mantiene los candidatos y las instrucciones del selector original. La propuesta opcional `role_geometry.py` queda disponible para investigarla por separado. El comando normal realiza una inferencia por votación. [Evidencia agregada](provenance.json)


The fictional Azure CPU test ran all four OCR views, checked both printed fields against their page and boxes, and verified private output in 1.620 seconds. The full verification process took 1.802 seconds. It used four deterministic test votes and zero model calls. The equivalent local smoke check uses the same CPU/OCR environment as the larger reader. [Test and versions](provenance.json)

La prueba ficticia en una CPU de Azure ejecutó las cuatro vistas OCR, comprobó que ambos valores correspondían a su página y recuadro, y verificó la salida privada en 1,620 segundos. El proceso de verificación completo tardó 1,802 segundos. Usó cuatro votos de prueba deterministas y cero inferencias del modelo. La prueba local utiliza el mismo entorno de CPU y OCR que el lector de nueve campos. [Prueba y versiones](provenance.json)

```sh
python3 -B ops/experiments/printed-layout/native/lean/test_lean_reader.py -v
```
