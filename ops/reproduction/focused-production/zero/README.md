# Shard 12 recovery / Recuperación de la partición 12

| Artifact / Artefacto | SHA-256 |
| --- | --- |
| Recovery registration / Registro | `e5b6a83725a08ef9a3b10cdf56f49a2e2baa9b0997377d2ae4e8bfa1e56c8670` |
| Worker ZIP, 51,362 bytes | `bfbb420f73ed2d24e79c53bd37f111f9481b2f339e7922ab3ad1ebda4d8003a3` |
| Bootstrap / Lanzador | `750b4946f311022e9a3977636461235bdf9f86287ae3185f98d3245990f85c44` |

## English

The focused plan divides 208 cases across 18 model processes. Shard 12 owns eleven original plan positions, at indices `range(12, 208, 18)`. Its separately registered recovery uses the same image, Apertus weights, five inference modules, printed-evidence prompts, frozen PDF and first-stage checkpoint bytes, field order and ledger as the primary worker. It passes the eleven cases in their original order to the same `predict_pending` function. For each case the model adjudicates missing identifiers, and a fresh native disposition uses the resulting extraction and ledger evidence. [Primary worker and inference profile](../README-en.md)

The recovery grant binds an observed failed primary execution to two later observations at least ten seconds apart and three ordered observer records. Its typed plan requires an empty retained list and exactly the eleven assigned integer positions. The worker checks the original source ZIP against the loaded primary modules, the PDF, checkpoint and ledger hashes, and the original storage versions. It checks for concurrent primary or predecessor output before inference, before each write and before closing the shard. Those observations establish which outputs were recoverable when checked. Earlier unrecorded model activity cannot be inferred from them.

The original Azure CPU run `dtnf` passed 45 synthetic recovery tests. An independent Ubuntu CPU run, `dtnr`, restored the registered 51,362-byte worker archive, passed five restoration and seven mixed-archive tests, and rejected a rehashed plan assigning the wrong positions. These checks used zero organizer documents and made zero model calls. [Verification record](source-verification.json)

The recovery writes a new journal entry and row per case, reads each back, then commits a status containing all eleven checkpoint digests. These rows carry attempt 1, the separate recovery phase, registration, worker, plan and authorization. Their checkpoint digests include this provenance. The 200-row competition CSV uses only the official case key, extraction and disposition. Use the mixed archive command to authenticate both kinds of receipt and rebuild the physical CSV from the 208 sealed rows. [Mixed archive command and inputs](../packaging/mixed-archive.md)

To rerun the actual prediction method, follow the [English replay guide](../../focused-replay-en.md) with `--shard 12` to select the eleven positions, or run all 18 disjoint shards for the complete cohort. Pass the final archived CSV and its independently authenticated SHA-256 to the guide's `compare` command. It reports the number of matching test rows. Full coverage also checks the physical CSV digest. The comparison requires fresh GPU results; the historical source-restoration checks only reconstruct the executable bytes.

### Verify the historical program offline

Use the original six deployment coordinates described in the [primary source guide](../README-en.md). The additional authorized JSON file contains `REPAIR` and `PREDECESSOR` (the two namespace UUIDs) and `OWNER` (the historical operator role). Obtain the worker and plan hashes independently from the authenticated recovery registration and grant. Keep the coordinate files, canonical plan and recorded ZIP inside the private working directory. The command reconstructs the four ZIP members and bootstrap, checks their hashes, checks the typed eleven-position allocation and compares the ZIP with the archived bytes. It prints hashes and sizes. Add `--output-archive "$NEW_PRIVATE_ARCHIVE"` to write the reconstructed ZIP to a new file.

```sh
python3 -I -B "$PRODUCTION/zero/restore_zero.py" \
  --coordinates "$COORDINATES" --repair-coordinates "$REPAIR_COORDINATES" \
  --worker-sha256 "$REGISTERED_WORKER_SHA" \
  --repair-plan "$REPAIR_PLAN" --repair-plan-sha256 "$REPAIR_PLAN_SHA" \
  --recorded-archive "$RECORDED_WORKER"
```

## Español

El plan distribuye 208 casos entre 18 procesos de inferencia. A la partición 12 le corresponden once posiciones del plan original, determinadas por `range(12, 208, 18)`. Su recuperación utiliza la misma imagen, los mismos pesos de Apertus, los cinco módulos de inferencia, las instrucciones que interpretan los datos impresos, los PDF y los resultados de la primera etapa. También conserva el orden de los campos y el libro contable. Pasa los once casos en su orden original a la misma función `predict_pending`. Para cada caso, el modelo evalúa los identificadores ausentes y emite una nueva decisión a partir de la extracción y la consulta contable. [Ejecutor principal y perfil de inferencia](../README-es.md)

La autorización de recuperación vincula la ejecución principal fallida con dos observaciones posteriores separadas por al menos diez segundos y con tres registros ordenados de observación. El plan exige una lista vacía de resultados conservados y las once posiciones enteras asignadas. El ejecutor comprueba el ZIP original frente a los módulos cargados, las huellas de los PDF, resultados previos y libro contable, y las versiones originales de almacenamiento. Comprueba antes de la inferencia, antes de cada escritura y antes del cierre si la ejecución principal u otra recuperación han generado resultados. Las observaciones indican qué resultados podían recuperarse en ese momento. La actividad anterior sin registro sigue siendo desconocida.

La ejecución original de CPU en Azure, `dtnf`, superó 45 pruebas sintéticas de recuperación. En otra ejecución de CPU en Ubuntu, `dtnr`, se reconstruyeron los 51.362 bytes del ZIP registrado, se superaron cinco pruebas de restauración y siete de archivo mixto y se rechazó un plan con posiciones alteradas y una nueva huella. Las pruebas utilizaron cero documentos del organizador y realizaron cero llamadas al modelo. [Comprobante de verificación](source-verification.json)

Para cada caso, la recuperación escribe un asiento de diario y una fila y vuelve a leer ambos. El registro de cierre contiene las once huellas. Las filas incluyen el número de intento 1, la fase de recuperación, el registro, el ejecutor, el plan y la autorización. Esos datos forman parte de la huella de cada fila archivada. El CSV oficial de 200 filas contiene la clave del caso, la extracción y la decisión. Use la orden para archivos mixtos para autenticar los comprobantes de ambos tipos y reconstruir el CSV a partir de las 208 filas selladas. [Orden y entradas del archivo mixto](../packaging/mixed-archive.md)

Para repetir la inferencia, siga la [guía en español](../../focused-replay-es.md) y añada `--shard 12` para seleccionar las once posiciones, o ejecute las 18 particiones disjuntas del conjunto completo. Proporcione el CSV final archivado y su SHA-256 autenticado por un canal independiente a la orden `compare`. Esta indica cuántas filas de prueba coinciden y, si están las 200 filas, comprueba la huella del CSV completo. La comparación de predicciones requiere una nueva ejecución en GPU. La verificación del código reconstruye los bytes del ejecutor histórico.

### Verificar el programa histórico en local

Utilice las seis coordenadas del despliegue original descritas en la [guía del código principal](../README-es.md). El JSON autorizado adicional contiene `REPAIR` y `PREDECESSOR` (los UUID de los dos espacios de nombres) y `OWNER` (el rol histórico del operador). Obtenga las huellas del ejecutor y del plan por un canal independiente a partir del registro y la autorización. Guarde los archivos de coordenadas, el plan y el ZIP dentro del directorio privado de trabajo. La orden anterior reconstruye los cuatro ficheros del ZIP y el lanzador, verifica sus huellas y las once posiciones del plan, y compara cada byte del ZIP con la copia archivada. Para guardar el resultado en un fichero nuevo, añada `--output-archive "$NEW_PRIVATE_ARCHIVE"`.
