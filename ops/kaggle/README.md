# Submit the verified CSV · Enviar el CSV verificado

Run the operator on a private Linux or macOS host with Python 3.11 or later. Sign into Kaggle, confirm that your account belongs to team **Foster** in `hackapertus-artificialy`, and accept the competition rules. Supply `KAGGLE_API_TOKEN` to the process through your secret manager. The operator sends the CSV to Kaggle’s signed storage destination and saves submission metadata in the private directory you choose.

Ejecute la herramienta en un equipo privado con Linux o macOS y Python 3.11 o posterior. Inicie sesión en Kaggle, compruebe que su cuenta pertenece al equipo **Foster** en `hackapertus-artificialy` y acepte las reglas del concurso. Proporcione `KAGGLE_API_TOKEN` al proceso mediante el gestor de secretos. La herramienta envía el CSV al destino de almacenamiento firmado por Kaggle y guarda los datos del envío en el directorio privado que elija.

In the team workspace, the private launcher reads only the `KAGGLE_API_TOKEN` assignment from the workspace root’s `.env` (`../../../.env` from the entry repository). Git ignores this file and its permissions are `0600`. For the published operator, inject that single variable into the process environment, then run the `--status-only` command below to check access. `ops/kaggle/.env.example` documents the variable name.

En el espacio de trabajo del equipo, el lanzador privado lee únicamente la asignación `KAGGLE_API_TOKEN` del archivo `.env` situado en la raíz (`../../../.env` desde el repositorio de la candidatura). Git ignora el archivo y sus permisos son `0600`. Para usar la herramienta publicada, inyecte esa variable en el entorno del proceso y ejecute la orden con `--status-only` que aparece más abajo para comprobar el acceso. `ops/kaggle/.env.example` indica el nombre de la variable.

Use the CSV and its matching audit from `verify/collect.py`. The audit must cover all 200 test invoices and eight labeled controls across both payment classes. Set `DATA` to the organizer’s dataset directory, `CSV` and `AUDIT` to the verified files, and `STATE` to a private directory dedicated to this submission. Run the commands from the repository root. Use the same paths for every retry.

Use el CSV y la auditoría correspondiente de `verify/collect.py`. La auditoría debe incluir las 200 facturas de prueba y ocho controles etiquetados de las dos clases de pago. Asigne a `DATA` el directorio de datos del organizador, a `CSV` y `AUDIT` los archivos verificados y a `STATE` un directorio privado dedicado a este envío. Ejecute las órdenes desde la raíz del repositorio. Conserve las mismas rutas en cada intento.

```sh
install -d -m 700 "$STATE"
python3 ops/kaggle/submit_once.py "$CSV" "$AUDIT" \
  --template "$DATA/submission.csv" --state-dir "$STATE" --status-only
```

When ready to submit, run the command below once. Preserve `STATE` and its `submission-receipt.json` through scoring. Use the `--status-only` command above to recover the reference and public score after an interrupted request. If the phase remains `creating`, check again after Kaggle has updated submission history. A completed score appears in `receipt.publicScore`. Kaggle can also return the team in `receipt.teamName` and the submission reference in `receipt.ref`.

Cuando quiera enviar el archivo, ejecute la siguiente orden una vez. Conserve `STATE` y su archivo `submission-receipt.json` hasta que termine la evaluación. Tras una interrupción, use la orden anterior con `--status-only` para recuperar la referencia y la puntuación pública. Si la fase sigue en `creating`, vuelva a consultar cuando Kaggle haya actualizado el historial. La puntuación figura en `receipt.publicScore`. Kaggle también puede devolver el equipo en `receipt.teamName` y la referencia en `receipt.ref`.

```sh
python3 ops/kaggle/submit_once.py "$CSV" "$AUDIT" \
  --template "$DATA/submission.csv" --state-dir "$STATE"
```
