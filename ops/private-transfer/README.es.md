# Protección de procesos para transferencias privadas

`safe_process.py` ejecuta un comando de nube con la entrada estándar desactivada y redirige ambos canales de salida antes de iniciar el proceso. El llamador recibe únicamente una fase validada, un estado fijo y un código de salida numérico.

Use `run_quiet` en el límite exterior del operador cuando el progreso o los errores puedan contener nombres privados de objetos, rutas locales, cuerpos de respuestas remotas o identificadores de registros.

```python
from pathlib import Path

from safe_process import run_quiet


result = run_quiet(
    ["cloud-cli", "upload", "--source", "private-input"],
    phase="private_transfer",
    timeout_seconds=900,
    cwd=Path.cwd(),
)
print(result.public())
```

No incluya credenciales, identificadores privados, rutas ni argumentos del comando en `phase`. Trate `failed`, `timed_out` y `unavailable` como resultados terminales saneados. Investigue un fallo privado dentro de su entorno de ejecución protegido.

Ejecute la batería ficticia desde este directorio con `python -m unittest -q test_safe_process.py`. Las pruebas escriben un nombre de PDF inventado en la salida estándar y en la salida de error para procesos correctos, fallidos y agotados, y confirman que nunca llega al llamador.

`context_builder.py` crea un directorio nuevo para la carga a partir de una lista positiva explícita de archivos relativos. Completa todas las validaciones antes de crear el destino. Rechaza enlaces simbólicos, extensiones de claves privadas, líneas completas de cabeceras PEM privadas, miembros duplicados, archivos fuente modificados y rutas que salgan de la raíz. Cree el archivo para la nube únicamente desde el directorio devuelto y elimine ese directorio al terminar la carga.

Ejecute las dos baterías ficticias con `python -m unittest -q test_safe_process.py test_context_builder.py`. Las pruebas del contexto confirman que un archivo no incluido se omite y que una extensión privada, una cabecera PEM privada y un enlace simbólico ficticios fallan antes de crear el destino.
