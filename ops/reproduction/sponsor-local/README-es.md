# Cómo procesar facturas nuevas del patrocinador en local

Este procedimiento genera un CSV ordenado a partir de sus propios PDF y de un registro contable local en SQLite. En la primera etapa, Apertus 8B lee cada PDF. En la segunda etapa, opcional, se conserva la extracción y se pide al modelo base Apertus 70B una predicción de pago. Ambas etapas se ejecutan en Docker con la red externa desactivada. Las predicciones requieren revisión humana. En la muestra histórica de 24 facturas, el modelo base 70B recomendó pagar las 3 facturas que correspondía pagar, pero también recomendó pagar 19 de las 21 que debían quedar retenidas. [Evaluación histórica de 70B](../../../technical_report.md#historical-70b-decision-replays--ensayos-históricos-de-decisión-con-70b) · [English](README-en.md)

Para aplicar el adaptador de decisión entrenado de Foster-One a sus facturas después de la primera etapa, siga la [guía de Foster-One sin conexión](foster-one-es.md).

## Entregas históricas y facturas nuevas

| Pregunta | Archivos necesarios y comando |
| --- | --- |
| ¿Puedo reconstruir el CSV enviado originalmente? | En la revisión `0f4dd65a192861f1fa44c3d72a43fc54a368b90d3881fecd9101c2de6af5fb95` del repositorio de la candidatura, `reconstruct.py` comprueba la correspondencia original entre casos y ejecuciones, su huella autenticada de forma independiente, los resultados archivados y los archivos del organizador. Se necesita acceso autorizado a esos materiales. El CSV reconstruido tiene 200 filas y ocupa 84 679 bytes. Su SHA-256 es `f8a492c2f47242de2ac5f0f14aa0c79feed979c27b7de46cd8862e34a6410d17`. Para repetir la inferencia original, `rerun_native.py commands` solicita las imágenes que correspondan de entre las siete utilizadas, los PDF originales, el registro contable y los pesos exactos de 8B. Ejecute los comandos generados y use `compare` para medir la concordancia. La repetición independiente de una de las filas enviadas coincidió exactamente con el original. La correspondencia archivada solo asigna imágenes a los casos históricos. [Comandos originales](../README.md) · [Comprobante de la fila reproducida con el modelo nativo](../submitted-row-replay.json) |
| ¿Puedo repetir la variante histórica centrada en los identificadores? | En la revisión `631b9468bd4fd56b058c1e661c231f1a29150bedecb3abe4f09a7a9551e316db` del repositorio de la candidatura, `replay_focused.py commands` ejecuta la inferencia sobre 200 facturas de prueba y ocho facturas de desarrollo. Utiliza la imagen privada, los PDF y el registro contable originales, el plan aprobado, la copia verificada del modelo 8B y los puntos de control originales sin procesar. Estos últimos fijan los tiempos y contadores de la ejecución. `focused-production/packaging/repack.py` reconstruye el CSV auditado byte a byte a partir de los resultados archivados. La herramienta de línea de comandos para candidatos también permite ejecutar las variantes `focused` y `lean` a partir de los resultados de referencia autorizados y puntuar conjuntos etiquetados. [Repetición con el modelo nativo](../focused-replay-es.md) · [Herramienta de empaquetado](../focused-production/README-es.md) · [Ejecución, recopilación y puntuación en la revisión 08e034a5](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-artificialy-entry/blob/08e034a5feb13c3c75108a5315ad3bcce42b4f2085061bf2d9a0d8fc1e24dd0c/ops/candidates/README.md) |
| ¿Puedo repetir las decisiones históricas del modelo base 70B? | Siga la guía bilingüe `FOCUSED200-REPLAY.md` en la revisión `698cf96b` del repositorio del modelo. El comando `bash replay.sh` ejecuta el proceso de la revisión fija `87ceb96e` y compara las 200 decisiones con el sello original. Se necesita la proyección autorizada de los resultados de la variante `focused`, el registro autenticado que los vincula, el sello original, una copia de los 13 archivos del modelo y la imagen exacta ya cargada. El proceso 70B recibe los campos extraídos y los indicadores contables de esa proyección. Para procesar PDF nuevos, comience por la etapa local de 8B que se describe a continuación. [Reproducción exacta de la ejecución histórica de 70B](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-ai-apertus-70B-model/blob/698cf96bbf954218b4eb62aa74a031012b418f4fa61fb924d2ee14a4f95b52a2/operator/FOCUSED200-REPLAY.md) |

## Preparar el entorno de ejecución y los datos

Para las etapas de extracción con 8B y de decisión opcional con el 70B sin adaptador que se describen a continuación, utilice una copia limpia y autorizada del código de este repositorio en la revisión `d55be40b2ca8061c2d0aeed945bea0967beff0ee06e66d0743250f2a5013374a`. Antes de desconectarse, construya la imagen y coloque los archivos del modelo correspondiente directamente en un directorio exclusivo, como archivos ordinarios. Ambos cargadores comprueban el inventario, el tamaño y el SHA-256 de cada archivo. También puede transferir las imágenes de forma privada con `docker save` y `docker load`. El entorno puede ejecutarse sin una sesión de Azure del equipo. [Dockerfile del entorno](../../../Dockerfile) · [Manifiesto del modelo 8B](../../../selfhost/checkpoint.json)

Para la primera etapa, utilice Ubuntu Linux/amd64 con Docker configurado para NVIDIA, una Tesla T4 con 16 GiB de VRAM y recursos suficientes para el límite de 8 CPU y 56 GiB de RAM del contenedor. El modelo `swiss-ai/Apertus-v1.5-8B`, revisión `1519de0ae7f3d114879291810a58259966f64c99`, consta de 14 archivos. Ejecute los comandos con una cuenta sin privilegios de superusuario que tenga acceso a Docker. Utilice rutas absolutas distintas y sin comas para las entradas privadas, las salidas y los pesos. El usuario que invoque el proceso debe tener permiso de lectura. Antes de empezar, consolide en la base de datos SQLite los cambios pendientes y ciérrela. Mantenga la base y los PDF intactos durante la ejecución.

| Ruta dentro de `SPONSOR_DATA` | Contenido |
| --- | --- |
| `ids.csv` | CSV en UTF-8 con una sola columna llamada `id`. Incluya entre 1 y 400 identificadores únicos y estables en el orden deseado para la salida. Cada identificador consta de `doc-` seguido de exactamente 12 dígitos hexadecimales en minúscula. |
| `pdfs/` | Un archivo ordinario llamado `<id>.pdf` por factura seleccionada, por ejemplo, `doc-000000000001.pdf`. Cada PDF puede ocupar hasta 32 MiB y tener hasta 30 páginas. |
| `ledger.sqlite` | Base SQLite autónoma de hasta 64 MiB. Debe contener las tablas `vendors(vendor_key,name,uid,iban)`, `blacklist(name,uid,iban)` y `paid_invoices(vendor_key,invoice_number,paid_on)`. Use claves de proveedor coherentes entre tablas y fechas en formato ISO en `paid_on`. Se admiten tablas vacías. [Lector del registro contable](../../../offline/ledger.py) |

Como alternativa, establezca `SPONSOR_MANIFEST=submission.csv` y proporcione un `submission.csv` en el formato vacío del organizador. Debe tener la cabecera exacta `id,extraction,disposition`, 200 identificadores distintos, las dos celdas de predicción vacías en cada fila y una correspondencia exacta entre los identificadores y los nombres de los PDF. Omita las etiquetas de referencia en ambos formatos de entrada.

```sh
export ENTRY=/absolute/path/to/foster-artificialy-entry
export FOSTER_IMAGE=foster-sponsor-entry:local
docker build --platform linux/amd64 --target runtime -t "$FOSTER_IMAGE" "$ENTRY"

export SPONSOR_DATA=/absolute/path/to/private-inputs
export SPONSOR_OUTPUT=/absolute/path/to/new-private-output
export SPONSOR_SNAPSHOT=/absolute/path/to/apertus-8b-snapshot
install -d -m 700 "$SPONSOR_OUTPUT"
bash "$ENTRY/ops/reproduction/sponsor-local/sponsor-run.sh" focused8
```

Una sola instancia de 8B permanece cargada y realiza una extracción inicial de tipo R8 para cada documento. El lector de identificadores archivado vuelve a leer la superficie visible del PDF para buscar el UID del emisor y el IBAN del acreedor cuando falten. A continuación, recalcula los indicadores del registro contable y solicita a 8B una nueva decisión de pago. El contenedor monta las entradas en modo de solo lectura. Si se completa el lote, `$SPONSOR_OUTPUT/focused/result/` contiene `predictions.csv`, `records.jsonl` y `receipt.json`. El CSV conserva el orden del manifiesto. Los registros privados de cada caso vinculan mediante huellas digitales el PDF, los campos extraídos y los indicadores contables. El comprobante indica el número de filas aceptadas, el total de filas y las huellas de los dos archivos de salida. El directorio final solo se publica si se completa todo el lote. Para otra ejecución, elija un directorio de salida nuevo. [Programa de entrada de 8B](sponsor_batch.py) · [Proceso nativo de lectura de identificadores](focused.py)

## Predicción opcional con el modelo base 70B

Use Ubuntu Linux/amd64 con 24 hilos de CPU disponibles e instrucciones nativas `avx512_bf16` o `amx_bf16`. La máquina utilizada en la ejecución histórica tenía 384 GiB de RAM. La copia de 13 archivos del modelo `swiss-ai/Apertus-v1.5-70B`, revisión `b212ebf8758bcd8200cc26b83a3f14759a94aa56`, ocupa 144 644 997 492 bytes. Exporte los cinco archivos que aparecen a continuación desde el repositorio autorizado del modelo del equipo. El adaptador verifica de forma independiente el SHA-256 de cada uno.

```sh
export MODEL_REPO=/absolute/path/to/foster-ai-apertus-70B-model
export SPONSOR_70B_SOURCE=/absolute/path/to/new-private-70b-source
install -d -m 700 "$SPONSOR_70B_SOURCE"
git -C "$MODEL_REPO" archive 87ceb96ead6e67f059b17416b0d7fc2c673abb98e49b44fd7823282fc572ec1b \
  model.py decision_batch.py decision_inputs.py decision_protocol.json checkpoint.json \
  | tar -x -C "$SPONSOR_70B_SOURCE"
export SPONSOR_SNAPSHOT=/absolute/path/to/apertus-70b-snapshot
bash "$ENTRY/ops/reproduction/sponsor-local/sponsor-run.sh" raw70
```

Si utiliza otra máquina para esta etapa, cargue previamente la imagen, asigne a `ENTRY`, `FOSTER_IMAGE`, `SPONSOR_DATA` y `SPONSOR_OUTPUT` los valores locales correspondientes y transfiera de forma privada los mismos PDF, el registro contable y el directorio `focused/result/`. Establezca `SPONSOR_FOCUSED_RECEIPT_SHA` con el SHA-256 de `receipt.json` de la primera etapa, obtenido por una vía independiente desde la máquina que lo generó. Antes de cargar los pesos, el adaptador verifica el comprobante, las huellas de los PDF, el CSV y los registros, y vuelve a calcular los indicadores contables para comprobarlos. Ejecuta la función nativa `generate_one` de la revisión fija una vez por factura, con la respuesta limitada a Y (1089) o N (1078). Solo puede cambiar la columna de decisión del CSV. En `raw70/result/` se escriben `predictions.csv`, los registros privados por fila de `records.jsonl` y un comprobante global `receipt.json` con las huellas del código fuente, el protocolo y la salida. Para puntuar un conjunto etiquetado autorizado, utilice la herramienta de evaluación de candidatos con sus predicciones privadas y el CSV de referencia. [Programa de entrada de 70B](decision70.py) · [Instrucciones oficiales de puntuación](../../candidates/README.md)

## Alcance de la verificación

La T4 de Azure acertó 14 de los 15 campos de una factura ficticia registrada y tomó la decisión de pago correcta. Consulte el [desglose por campo y el procedimiento para su propia T4](native-check/README-es.md).

La compilación de Azure para CPU `dtn2` superó las 23 pruebas con facturas ficticias en Ubuntu 24.04. La ejecución verificó 47 archivos de código y comprobó los dos puntos de entrada de Python y tres configuraciones de Docker. Las pruebas hicieron ocho conexiones al bucle local, invocaron el renderizador de Poppler cinco veces, invocaron Tesseract 12 veces y abrieron SQLite 54 veces. Una herramienta sustitutiva registró los argumentos de lanzamiento de Docker. Las pruebas utilizaron modelos simulados y no cargaron pesos nativos. [Comprobante agregado de verificación](qa-receipt.json)

Para obtener una puntuación de extremo a extremo con los modelos nativos sobre facturas nuevas del patrocinador, hay que ejecutar los comandos anteriores con el equipo especificado y comparar la salida con facturas etiquetadas de forma independiente. El archivo original y los comprobantes de las filas reproducidas con inferencia nativa corresponden a sus respectivas entradas históricas.
