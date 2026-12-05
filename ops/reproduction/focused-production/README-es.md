# Código de producción de la candidatura de UID e IBAN

La candidatura parte de 208 resultados originales aceptados. Vuelve a leer cada PDF y pide al modelo Apertus fijado que revise el UID del proveedor o el IBAN de pago cuando el dato falta. Vuelve a calcular los indicios contables y obtiene una decisión nativa nueva para todas las facturas, incluso si ya tenían ambos identificadores. El CSV contiene los 200 casos de prueba en el orden oficial. Los ocho controles de entrenamiento se conservan por separado en registros privados. [Identidad y huellas de producción](production-profile.json)

| Componente | Identidad verificada |
| --- | --- |
| Modelo | `swiss-ai/Apertus-v1.5-8B`, revisión `1519de0ae7f3d114879291810a58259966f64c99` |
| Imagen Linux/amd64 | Compilación Azure `dtaq`, OCI `sha256:cff8889fef6986a96ed040b6efafd3baf8fcd5f6d63573221637d98e25c4b85c` |
| Ejecución | NVIDIA Tesla T4, doble cuantificación NF4, cálculo FP32 y contexto de 4.096 tokens |
| Cinco módulos nativos | SHA-256 agregado `f8868980172fea3867c943e221a28251f713bca2a648516bcfdd2340e2eac05f` |
| ZIP del trabajador | Dos ficheros, SHA-256 `caf89e28349a14bc5aea3b47528a880c3369b3b884f66c084e2a9e946e642dce` |
| Distribución | Fase `focused_candidate`, 18 particiones intercaladas para 200 casos de prueba y ocho controles |
| Versión autorizada | `2d390d728ba099d4ba40208bb42d448f7ca63535ae76562f5ad954ebb2ebccbc` |
| Plan fijado | `367a3f92600a29815baf8dcad6d01a9b68908b830a0a3dd3fb721e0f0ab09a08` |

La primera etapa utilizó siete revisiones del trabajador. La segunda usa el mismo código y los mismos pesos en todos los casos. Para cada identificador ausente extrae opciones impresas, pide al modelo que elija una y, cuando selecciona un valor, pide una segunda confirmación de su función. La extracción resultante y los indicios contables entran en la decisión. El método normal utiliza generación voraz con un máximo de 48 tokens. Un error del modelo puede activar la recuperación nativa con dos opciones. [Huellas de las instrucciones y del decodificador](prompt/expected.json)

## Verificar el código sin facturas

Defina `ENTRY` con la ruta absoluta del repositorio y `PRODUCTION` con `$ENTRY/ops/reproduction/focused-production`. Utilice Python 3.11 o posterior. La primera orden vuelve a calcular las siete huellas de las instrucciones fijas a partir del código y verifica el manifiesto del modelo. La opción de Git verifica los ficheros históricos `offline/run.py` y `service/server.py` en la revisión `c2b8e45cf57c98f8f097d5ff126eb702b2bf5be65743eca88abf3c1a68d233d9`. En la imagen autorizada de producción se puede añadir `--oci-root /` para verificar los archivos históricos instalados. Los textos de cada factura, sus opciones e indicios contables entran en los mensajes durante la inferencia.

```sh
python3 -I -B "$PRODUCTION/prompt/verify.py" --entry-root "$ENTRY"
python3 -I -B "$PRODUCTION/prompt/verify.py" --entry-root "$ENTRY" --git-history
```

Para obtener el trabajador original utilice el JSON privado del equipo con seis datos de configuración sin credenciales. Las claves son `ACCOUNT` (cuenta de almacenamiento), `CONTAINER` (contenedor), `REGISTRY` (nombre de registro), `OUTPUT` y `SOURCE` (solo los UUID de los espacios de resultados y origen) y `JOB_NAME` (nombre del trabajo). Elija directorios privados nuevos dentro del espacio de trabajo actual. La primera orden verifica las huellas sin escribir resultados. La segunda crea el ZIP, sus dos ficheros, el lanzador y el módulo nativo combinado. La tercera restaura los cinco módulos de inferencia a partir de ese último fichero y de los cuatro módulos de evidencias incluidos en el repositorio.

```sh
umask 077
python3 -I -B "$PRODUCTION/restore/restore.py" --coordinates "$COORDINATES" --verify-only
python3 -I -B "$PRODUCTION/restore/restore.py" --coordinates "$COORDINATES" --output "$PRIVATE_WORKER"
python3 -I -B "$ENTRY/ops/reproduction/focused-source/materialize.py" \
  --runner-file "$PRIVATE_WORKER/combined_run.py" --output "$PRIVATE_INFERENCE"
```

## Repetir la inferencia

En el entorno T4 autorizado, utilice los resultados originales archivados, su mapa de casos verificado, los PDF y el libro contable del organizador, los pesos reales, el plan fijado más arriba y la imagen local. Las guías incluyen la orden íntegra para ejecutar los 208 casos con el modelo cargado una vez, respetar las 18 particiones, repetir una posición o comparar un conjunto de particiones independientes con el CSV auditado. La comparación verifica los bytes físicos UTF-8, los finales de línea LF, el JSON compacto con las claves ordenadas y el orden oficial. [Guía de repetición en español](../focused-replay-es.md) · [English guide](../focused-replay-en.md)

Cada repetición requiere los bytes archivados de la primera etapa. Los resultados originales incluyen tiempos y contadores. Comprobar la igualdad de una candidatura recién inferida exige completar la repetición y compararla con su CSV auditado. La reconstrucción de la primera candidatura y las pruebas sintéticas de CPU miden operaciones distintas. La compilación de producción `dtkg` superó 120 pruebas de CPU en Azure. El código de repetición ya había superado 16 pruebas sintéticas con un sustituto del modelo. [Verificación del código de repetición](../focused-replay-cpu-proof.json)

## Reconstruir el CSV auditado a partir de los resultados nativos

La recuperación registrada por separado conserva este método de inferencia para las once posiciones originales de la partición 12. Sus registros archivados tienen su propio ejecutor, autorización y huellas de diario. [Código de recuperación, formato de los comprobantes y repetición](zero/README.md)

En el formato principal, el empaquetador conserva cada resultado nativo aceptado junto con las huellas del PDF y del resultado previo. A partir de la auditoría autenticada y del archivo en ese formato, la orden siguiente verifica los 208 registros y escribe los 200 casos de prueba. También comprueba las recuperaciones registradas en el formato principal. Una recuperación de la partición 12 registrada por separado requiere verificar el archivo mixto como se describe en su guía. [Formato principal](packaging/README.md) · [Recuperación de la partición 12](zero/README.md)

```sh
python3 -I -B "$PRODUCTION/packaging/repack.py" --archive "$PRIVATE_ARCHIVE" \
  --template "$DATA/submission.csv" --audit-sha256 "$FINAL_AUDIT_SHA" \
  --csv-sha256 "$FINAL_CSV_SHA" --output "$NEW_PRIVATE_CSV"
```

Las compilaciones de CPU `dtms` y `dtmt` superaron las 19 pruebas en Azure. La compilación final reconstruyó exactamente los 30.169 bytes del ZIP de producción. Verificó los cinco ficheros restaurados, siete instrucciones fijas y 19 ficheros dentro de la imagen OCI original. Utilizó cero documentos del organizador y cero llamadas al modelo nativo. [Comprobante de verificación](source-verification.json)
