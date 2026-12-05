# Reproducir la prueba de 8B con una factura

Esta prueba ejecuta el modelo 8B en una Tesla T4 del patrocinador con la primera de dos facturas ficticias que el equipo ya había ensayado. El proveedor, el libro contable y la respuesta de referencia se crearon antes de registrar la prueba. El protocolo fija la selección en el índice cero. El modelo recibe el PDF, la lista de identificadores y el libro contable. Un proceso independiente en CPU compara la predicción congelada con la respuesta privada. [Protocolo registrado](registration.json) · [English](README-en.md)

**Verificación previa.** En Ubuntu 24.04, la ejecución `dtpc` reprodujo la huella de la factura de prueba con la biblioteca SQLite de Jammy y comprobó el evaluador oficial con controles derivados de la respuesta conocida. El control exacto acertó los 15 campos. El que alteraba el total y la decisión acertó 14 campos y obtuvo cero en clasificación y producto. El evaluador rechazó una predicción modificada que conservaba la huella anterior. Hubo cero llamadas al modelo. El procedimiento siguiente mide una predicción nueva en el equipo del patrocinador. [Comprobante de la verificación en CPU](ubuntu-preflight.json)

## Resultado medido en la T4 de Azure del equipo

El 5 de diciembre de 2026, el proceso 8B registrado generó un CSV de 428 bytes para la factura ficticia. El evaluador independiente en CPU verificó **14 de 15 campos tanto en la comparación exacta como tras la normalización**. Acertó los 10 campos con valor de referencia y conservó cuatro de los cinco nulos. El modelo rellenó `issuer.address.country`, ausente en la referencia. La decisión de pago fue correcta. La extracción ponderada oficial fue 0,9846153846. Con una sola clase, la clasificación fue 1 y el producto fue 0,9846153846. La extracción completa difirió en un campo. [Comprobante y desglose de los 15 campos](managed-native-proof.json)

Hubo seis llamadas iniciales, dos para revisar el identificador del proveedor y una para decidir el pago. El modelo generó 371 tokens. La carga duró 40,71 segundos y el procesamiento de la factura, 53,73 segundos. Azure registró 298 segundos para la T4 y 34 para la evaluación independiente. El coste bruto estimado de la verificación previa, la GPU y la evaluación fue de 0,169621 USD. [Tiempos, tarifas y huellas](managed-native-proof.json)

El proceso verificó los 14 archivos del modelo y alojó seis fragmentos en memoria sellada por el kernel. La inferencia se ejecutó sin credenciales de nube. El control de sockets de Python permitió las conexiones locales, rechazó las pruebas de dirección y DNS externos y registró siete conexiones locales durante la inferencia. El entorno no concedió un espacio de red privado, y la prueba no midió el tráfico de salida de las bibliotecas nativas ni de los subprocesos. El procedimiento del patrocinador emplea archivos regulares y Docker con `--network=none`. Queda pendiente verificarlo en un equipo del patrocinador. [Comprobante del aislamiento en Azure](managed-native-proof.json)

## Preparar el equipo

Utilice Bash en Ubuntu 24.04/amd64 con Python 3.12 del sistema, Git, `dpkg-deb`, Docker con soporte para NVIDIA y una cuenta sin privilegios de root con acceso a Docker. Para acceder a los montajes privados, el UID y el GID del contenedor deben corresponder a los de esa cuenta del equipo anfitrión, como ocurre en la configuración estándar de Docker con el servicio ejecutado como root. La inferencia utiliza una Tesla T4 de 16 GiB visible como GPU 0 en Docker y solicita 8 CPU y 56 GiB de RAM. Defina cuatro variables con rutas absolutas sin comas. [Instrucciones del ejecutor](../README-es.md) · [Manifiesto de los pesos](../../../../selfhost/checkpoint.json)

| Variable | Contenido |
|---|---|
| `ENTRY_REPO` | Clon autorizado de `20261204-hack-CH-BS-BSL-HackApertus/foster-artificialy-entry` con las cuatro revisiones del bloque de comandos. |
| `PRIVATE_PARENT` | Directorio privado existente para los archivos de trabajo, la referencia, la predicción y el comprobante del evaluador. |
| `JAMMY_DEB` | Paquete amd64 de Ubuntu Jammy `libsqlite3-0_3.37.2-2ubuntu0.10_amd64.deb`. Puede obtenerlo con `apt download libsqlite3-0:amd64=3.37.2-2ubuntu0.10` desde un repositorio Jammy que conserve esa versión. Se comprueba el SHA-256 antes de usarlo. |
| `SPONSOR_SNAPSHOT` | Los 14 archivos regulares de `swiss-ai/Apertus-v1.5-8B`, revisión `1519de0ae7f3d114879291810a58259966f64c99`, en un solo directorio legible por la cuenta que ejecuta Docker. El cargador comprueba el tamaño y la huella de cada archivo. |

## Ejecutar y verificar

Ejecute el [bloque único de comandos para ambos idiomas](README-en.md#commands). Construya las dos imágenes locales mientras tenga acceso a sus dependencias. Los contenedores de inferencia y evaluación se ejecutan después con la red externa deshabilitada.

1. El bloque extrae `prepare.py` y `score.py` de la revisión `317ad751…`. Del mismo repositorio recupera `tests/generate_synthetic_invoices.py` en `9586f875…` y `ops/offline-synthetic-proof.json` en `449166d8…`. Con SQLite 3.37.2, `prepare.py` comprueba los dos originales y selecciona la primera factura. La huella de `fixture/fixture.json` debe ser `c3d1938a6e790ea45a2c56dc2eed7542374b3c130461676d1b9b33257167808f`.
2. El ejecutor `sponsor-run.sh focused8` de la revisión `d55be40b…` monta solamente `fixture/data/` como datos del caso. Deja el resultado en `gpu-out/focused/result/` con `predictions.csv`, `records.jsonl` y `receipt.json`. Guarde la huella del comprobante fuera del directorio de salida antes de abrir la referencia.
3. El contenedor de CPU ejecuta `score.py` con la huella del caso en `--fixture-sha256`, la del comprobante congelado en `--receipt-sha256` y la respuesta en `--expected`. Comprueba el PDF, los bytes del libro contable, los indicadores recalculados y los archivos de predicción. Si utiliza otro equipo verificador, transfiera en privado el caso y el directorio de resultados, y comunique por un canal independiente la huella registrada en el equipo de inferencia. [Código del evaluador](score.py)

`cpu-out/measurement.json` muestra las coincidencias exactas y normalizadas de 15 campos y contabiliza por separado los campos con valor de referencia. Un valor nulo en la predicción y en la referencia cuenta como un campo correcto. Si coinciden los 15 campos exactos, la extracción completa coincide con la referencia. La extracción oficial pondera diez campos y la media de las cinco partes de la dirección. Al estar representada una sola clase, la clasificación vale uno si se acierta la decisión y cero en caso contrario. El producto es extracción × clasificación para esta factura. Una predicción íntegra puede obtener una puntuación parcial o cero.
