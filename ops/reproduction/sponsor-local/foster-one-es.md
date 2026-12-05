# Predecir decisiones de pago en facturas nuevas con Foster-One

El adaptador entrenado de Foster-One, de 4.097 parámetros, utiliza los campos extraídos de cada factura y seis comprobaciones del registro contable SQLite para proponer `pay` o `not_pay` a la persona que revisa el pago. Ejecute primero la etapa `focused8` con entre 1 y 400 PDF nuevos. Conserve la salida, los PDF originales y la base de datos. [Preparación de la primera etapa](README-es.md) · [English](foster-one-en.md)

## Preparar el código y los pesos

Asigne a `ENTRY` una copia limpia del repositorio de la candidatura en la revisión `14872f90ee15a3bed4b5d5240b87e5d127f71e3456fb882b5b4ee4a6007e5cd3`. Esa revisión contiene `foster_one.py` y el modo `foster-one` del lanzador. La revisión anterior `d55be40b2ca8061c2d0aeed945bea0967beff0ee06e66d0743250f2a5013374a` también puede generar los resultados de la primera etapa. Conserve los mismos 14 archivos ordinarios de `swiss-ai/Apertus-v1.5-8B`, revisión `1519de0ae7f3d114879291810a58259966f64c99`. Utilice una NVIDIA Tesla T4 con 16 GiB de VRAM en Ubuntu Linux/amd64. El contenedor solicita 8 CPU y 56 GiB de RAM.

En un equipo conectado con acceso autorizado a los repositorios privados del equipo en Git y Hugging Face, cree dos directorios privados nuevos. El programa comprueba el SHA-256 de los dos archivos de código y los cinco archivos de Hugging Face. Guárdelos como archivos ordinarios con las rutas indicadas.

```sh
export MODEL_REPO=/absolute/path/to/foster-ai-foster-one-model
export SPONSOR_HEAD_SOURCE=/absolute/path/to/head-source
export SPONSOR_HEAD_BUNDLE=/absolute/path/to/head-bundle
umask 077
mkdir -m 700 "$SPONSOR_HEAD_SOURCE" "$SPONSOR_HEAD_BUNDLE"
model_rev=d83f8ad32a53ef0aedd3f340412627b3445abda6a4320d233af4627428358e50
for name in candidate.py native.py; do
  git -C "$MODEL_REPO" show "$model_rev:ops/focused_head_probe/$name" > "$SPONSOR_HEAD_SOURCE/$name" || exit 1
done
hf download winsortf/foster-one predict.py adaptation.py nf4_runtime.py base-manifest.json \
  adapters/t4-nf4.safetensors --revision 1f28be7efe9697707d856f32a9e059b1c0295251 \
  --local-dir "$SPONSOR_HEAD_BUNDLE"
```

## Ejecutar y revisar las decisiones

En el equipo de confianza que generó la salida de la primera etapa, registre el SHA-256 de `$SPONSOR_OUTPUT/focused/result/receipt.json` con `sha256sum`. Si transfiere los datos a otro equipo, envíe la huella por separado mediante un canal autenticado. En el equipo con la T4, configure `ENTRY`, `FOSTER_IMAGE`, `SPONSOR_DATA`, `SPONSOR_OUTPUT` y `SPONSOR_SNAPSHOT` como en la primera etapa e indique las rutas locales de los dos directorios del adaptador. Docker desactiva la red externa. Para la inferencia bastan los archivos preparados.

```sh
printf '%s\n' 'Pegue el SHA-256 de 64 caracteres registrado en el equipo de origen y pulse Intro.'
read -r SPONSOR_FOCUSED_RECEIPT_SHA
export SPONSOR_FOCUSED_RECEIPT_SHA
bash "$ENTRY/ops/reproduction/sponsor-local/sponsor-run.sh" foster-one
```

El programa verifica el comprobante de la primera etapa, calcula las huellas del CSV, los registros por factura, los PDF y la base de datos, y repite las seis comprobaciones contables de cada factura. Ejecuta una pasada del modelo por factura. En `$SPONSOR_OUTPUT/foster-one/result/`, `predictions.csv` conserva el orden y los bytes exactos de cada extracción y escribe la decisión del adaptador en la última columna. El archivo privado `records.jsonl` vincula por huella cada identificador con su PDF, extracción, comprobaciones y texto de entrada. Incluye las decisiones del modelo base y del adaptador. `receipt.json` registra las revisiones del modelo y del adaptador, la huella del comprobante de entrada, el número de filas y las huellas de las salidas. [Programa de ejecución](foster_one.py)

Una ejecución en CPU con Ubuntu 24.04 superó las 25 pruebas con facturas ficticias. Ocho comprobaron este procedimiento, cuatro la extracción de la primera etapa y 13 la decisión con el modelo 70B sin adaptador. Las pruebas emplearon un sustituto del modelo y registraron cero predicciones nativas. [Comprobante de verificación en CPU](foster-one-qa.json)

En 24 facturas examinadas previamente, el adaptador aprobó correctamente 2 de las 3 que correspondía pagar y aprobó por error 1 de las 21 que debían retenerse. En otras ocho facturas ya examinadas, con extracciones corregidas, aprobó correctamente 2 de las 4 que correspondía pagar y aprobó por error 1 de las 4 que debían retenerse. Para evaluar su rendimiento con facturas nuevas del patrocinador, hay que ejecutar el modelo y comparar los resultados con etiquetas independientes. [Comparación histórica](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-ai-foster-one-model/blob/d83f8ad32a53ef0aedd3f340412627b3445abda6a4320d233af4627428358e50/ops/focused_head_probe/results.md)
