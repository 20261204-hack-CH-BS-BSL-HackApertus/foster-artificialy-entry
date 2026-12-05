# Recuperar el código de inferencia de identificadores

El inventario identifica los cinco módulos de Python exactos de la imagen original. Los cuatro módulos de `evidence/` reconocen identificadores impresos, comprueban a quién pertenecen, aplican OCR a recortes de página y realizan la selección con el modelo nativo. El quinto módulo, `combined_run.py`, llama a los anteriores y solicita al modelo una nueva decisión con los datos del registro contable. El archivo original también contiene ubicaciones de almacenamiento de un experimento privado anterior. Utilice una copia local autorizada o extráigalo de la imagen adquirida previamente.

Desde la raíz del espacio de trabajo, asigne a `TOOLS` la ruta de este directorio. Asigne a `IMAGE` el nombre completo del repositorio autorizado seguido de `@sha256:cff8889fef6986a96ed040b6efafd3baf8fcd5f6d63573221637d98e25c4b85c`. Asigne a `PRIVATE_OUTPUT` una ruta nueva dentro de un directorio privado existente en el espacio de trabajo. La primera orden usa Linux/amd64 con la red desactivada, lee un archivo y termina. Requiere Docker y una imagen local. La segunda solo necesita Python 3.9 o posterior.

```sh
umask 077
python3 -I -B "$TOOLS/materialize.py" --image "$IMAGE" --output "$PRIVATE_OUTPUT"
```

Para recuperar una copia del ejecutor ya archivada, use una ruta de salida nueva.

```sh
python3 -I -B "$TOOLS/materialize.py" --runner-file "$PRIVATE_RUNNER" --output "$PRIVATE_OUTPUT"
```

Ambas órdenes comprueban la huella de cada archivo y muestran el SHA-256 conjunto `f8868980172fea3867c943e221a28251f713bca2a648516bcfdd2340e2eac05f`. La salida incluye el ejecutor con su configuración histórica y debe guardarse en almacenamiento privado. La imagen original proporciona las dependencias, entre ellas el servicio del modelo, el adaptador de recuperación, el lector contable y los paquetes de idiomas del OCR. Esta verificación comprueba la identidad de los archivos. La documentación del directorio superior explica cómo repetir la inferencia y comparar las predicciones.
