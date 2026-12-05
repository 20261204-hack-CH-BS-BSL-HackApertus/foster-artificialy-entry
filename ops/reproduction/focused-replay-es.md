# Repetir la inferencia del identificador del proveedor y del IBAN

`replay_focused.py` parte del resultado original aceptado de cada factura. Vuelve a leer el PDF, aplica el evaluador Apertus fijado a los identificadores de proveedor e IBAN ausentes, vuelve a consultar el libro contable y obtiene una nueva decisión de pago del modelo nativo. Conserva los demás campos y los identificadores ya presentes. Cada repetición aceptada guarda un registro privado con las comprobaciones de los dos campos y las llamadas al modelo para la decisión final.

[Trabajador de producción, instrucciones y empaquetador del CSV](focused-production/README-es.md)

## Archivos y equipo

Utilice el entorno GPU privado del equipo con Linux/amd64, una NVIDIA Tesla T4, Docker con acceso al dispositivo y la imagen de la candidatura ya instalada. Su huella OCI es `sha256:cff8889fef6986a96ed040b6efafd3baf8fcd5f6d63573221637d98e25c4b85c`. La ejecución registrada utilizó doble cuantificación NF4 y cálculo FP32. Antes de cargar el modelo, el contenedor comprueba el inventario de archivos, sus tamaños y sus huellas. Obtenga las huellas del plan y de la ejecución terminada a través de los comprobantes privados autenticados del equipo.

El generador de órdenes y el comparador requieren Python 3.11 o posterior. Coloque `replay_focused.py` junto a la versión existente de `reconstruct.py` de la primera candidatura. Mantenga todos los archivos siguientes dentro del directorio de trabajo del entorno privado. Empiece con un directorio de salida nuevo.

| Variable | Entrada o salida privada |
| --- | --- |
| `TOOLS` | Directorio que contiene los dos archivos Python. |
| `DATA` | Directorio del organizador con la plantilla vacía `submission.csv`, `elsinore.sqlite` y los PDF en `train/` y `test/`. |
| `SEAL`, `MAP_SHA` | Archivo original verificado con `case-map.json` y `objects/`, y huella SHA-256 del mapa recibida por un canal independiente. |
| `PLAN`, `PLAN_SHA` | `plan.json` privado aprobado de la candidatura y su SHA-256. Debe identificar por su huella los 208 PDF y sus resultados originales. |
| `SNAPSHOT` | Directorio con los 14 archivos oficiales de Apertus. La revisión es `1519de0ae7f3d114879291810a58259966f64c99`. |
| `OUT` | Directorio de salida privado nuevo, dentro del espacio de trabajo y separado de las entradas. |

## Ejecutar todas las facturas o una posición

La ejecución predeterminada mantiene un modelo cargado para los 208 casos. Escribe los 200 casos de prueba en el orden de la plantilla oficial en `$OUT/focused-native/replayed.csv`. Los ocho controles de desarrollo tienen registros JSON privados. Ejecute las órdenes generadas en el equipo T4 autorizado.

```sh
umask 077
mkdir -m 700 "$OUT"
python3 -I -B "$TOOLS/replay_focused.py" commands \
  --dataset "$DATA" --seal "$SEAL" --map-sha256 "$MAP_SHA" \
  --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --snapshot "$SNAPSHOT" \
  --output "$OUT" > "$OUT/native-command.sh"
sh -e "$OUT/native-command.sh"
```

Para una posición del manifiesto privado, añada `--position "$POSITION"` al generador. Se pueden indicar varias posiciones. Para repetir la distribución de producción, ejecute `--shard 0` hasta `--shard 17`, con directorios de salida independientes. Cada contenedor conserva el modelo en memoria y procesa las posiciones intercaladas de su partición. Los documentos seleccionados, los resultados originales, el mapa de casos, el libro contable, la plantilla vacía, los pesos y el código se montan en modo de solo lectura. El contenedor desactiva la red externa y mantiene el transporte HTTP del modelo en la interfaz local.

La inferencia crea `focused-native/` de forma exclusiva. Una interrupción conserva los casos ya escritos para su diagnóstico. Para repetir una selección incompleta, utilice un directorio de salida nuevo. La ejecución completa produce `complete.json` y muestra su SHA-256.

## Comparar con una candidatura auditada

Una vez terminada la inferencia, facilite el CSV privado de la candidatura y su huella SHA-256 verificada de forma independiente. El comparador verifica los bytes UTF-8, el JSON compacto con claves ordenadas, los finales de línea LF y el orden del organizador. La orden de inferencia se ejecuta sin montar el archivo de referencia. Realice la comparación en el entorno autorizado.

```sh
python3 -I -B "$TOOLS/replay_focused.py" compare \
  --dataset "$DATA" --seal "$SEAL" --map-sha256 "$MAP_SHA" \
  --plan "$PLAN" --plan-sha256 "$PLAN_SHA" \
  --run "$OUT/focused-native" "$COMPLETION_SHA" \
  --reference "$REFERENCE_CSV" --reference-sha256 "$REFERENCE_SHA"
```

Para reunir particiones completas y disjuntas, repita `--run DIRECTORIO SHA256`. El informe indica el número de filas de prueba idénticas y la cobertura. Con los 200 casos de prueba incluye además la huella del CSV completo. Para una ejecución completa, también comprueba los bytes del archivo `replayed.csv` frente a la huella de finalización y las filas de inferencia. Una diferencia con la referencia devuelve el código de salida 3. Los JSON individuales contienen evidencias OCR y datos privados de factura.

## Alcance

La compilación de CPU `dtjw` en Azure superó las 16 pruebas sintéticas. Una simulación completa produjo 200 filas de prueba idénticas byte a byte y ocho registros de control. Las pruebas utilizaron el transporte HTTP local, un libro contable real de prueba en SQLite y un PDF ficticio procesado con Poppler y Tesseract. También rechazaron un CSV modificado, un CSV ausente y un enlace simbólico a un archivo con los mismos bytes. La compilación anterior `dtjf` verificó los cinco módulos históricos, probó su restauración y reconoció un PDF ficticio en los dos modos OCR. Las pruebas utilizaron cero documentos del organizador y realizaron cero llamadas reales al modelo. [Comprobante de la verificación en CPU](focused-replay-cpu-proof.json)

El panel independiente registrado comprendía 24 proveedores. La extracción ponderada pasó de 0,70609 a 0,74936 y el producto del organizador de 0,35304 a 0,37468. Ambos métodos retuvieron las 24 facturas. Tres eran pagaderas. El resultado formal fue inconcluyente. Estas cifras miden la calidad predictiva en este panel. La reproducción exacta de una candidatura concreta requiere completar la nueva inferencia y contrastarla con los bytes auditados de ese CSV.

La primera candidatura utilizó siete imágenes históricas. Su archivo independiente reconstruyó exactamente las 200 filas enviadas y una repetición nativa de un PDF de prueba seleccionado previamente reprodujo su fila original. Estas comprobaciones corresponden a la primera candidatura.

El plan de la candidatura vincula los bytes de cada resultado original archivado, incluidos los tiempos y contadores de generación. Una repetición original puede producir la misma extracción y una huella distinta para el registro completo. Esta orden requiere acceso al archivo original. Para medir la primera etapa por separado a partir de los PDF del organizador, utilice la herramienta de repetición original. Demostrar la igualdad completa desde una inferencia original nueva hasta el resultado de esta candidatura requeriría una comparación de ambas etapas. El método que revisa el número de factura y la fecha de emisión utiliza otro procedimiento y sus propios comprobantes.

Los cinco módulos de inferencia de la imagen OCI tienen la huella agregada `f8868980172fea3867c943e221a28251f713bca2a648516bcfdd2340e2eac05f`. El [inventario de fuentes](focused-source/README-es.md) incluye cuatro módulos portables de evidencias y explica cómo recuperar el quinto módulo exacto.

## Repetir las pruebas sintéticas

En el entorno autorizado, defina `IMAGE` con la referencia local completa de la imagen fijada por su huella y `TOOLS` con la ruta de este directorio. Los tres módulos crean su propio PDF y su base de datos SQLite en directorios temporales. Las pruebas prescinden de los pesos del modelo y de archivos del organizador.

```sh
docker run --rm --pull=never --platform=linux/amd64 --network=none --read-only \
  --cap-drop=ALL --security-opt=no-new-privileges --tmpfs /tmp:rw,size=512m \
  --env HF_HUB_OFFLINE=1 --env HOME=/tmp --workdir /reproduction \
  --mount "type=bind,src=$TOOLS,dst=/reproduction,readonly" \
  --entrypoint python3 "$IMAGE" -B -m unittest test_replay_focused test_pipeline test_physical_csv
```
