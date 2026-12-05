# Apertus disposition calibration / Calibración de decisiones de Apertus

## English

This experiment adds a fitted correction to the difference between the original Apertus pay and hold token scores. It uses five aggregate values from the exact structured evidence given to that forward pass. The weights apply to a blacklist or known prior payment, contradictory party or bank evidence, corroborating supplier or bank evidence, missing core fields, and a contradiction in printed amounts or dates. Training balances the two true classes and fits six coefficients with L2 regularization and an L1 norm cap of 12. The coefficient on the native margin stays at one. A corrected margin strictly above zero forecasts pay for the fictional organizer task.

The development carrier validated the original token IDs, model and prompt hashes and both logits before calling `residual.project` with those facts and the existing eligibility flags. For fitting, `residual.forecast` accepts the 104 projected records in the original order and a mapping of the 64 fit document IDs to binary labels. It returns a private row packet and the model fitted to those 64. The 64 forecasts each exclude the corresponding supplier from fitting. The historical 32 and eight rendered views use the single full-fit model. Four PDF views repeat a historical document and two other PDFs have a supplier in the fit population.

Freeze the full result and verify its digest before reading evaluation labels. `calibration_score.evaluate` takes the frozen rows and a mapping from (cohort, document ID) to the binary target. `exposure.exposure_sensitivity` additionally uses the custodian’s verified per-document supplier exposure classification. Predictions, classifier coefficients, individual supplier identifiers, invoice content and payment details belong in the private execution environment. Weighted extraction 0.6625 applies to the eight focused PDF extractions together.

## Español

El experimento añade una corrección aprendida a la diferencia entre las puntuaciones originales de los tokens de pago y retención de Apertus. Utiliza cinco valores agregados de las mismas evidencias estructuradas que recibió el modelo. Representan una inclusión en la lista de bloqueo o un pago anterior confirmado, contradicciones sobre el proveedor o la cuenta, corroboración del proveedor o la cuenta, campos esenciales ausentes y contradicciones entre importes o fechas. Se equilibran las dos clases y se ajustan seis coeficientes mediante regularización L2 con una cota de 12 sobre la norma L1. El margen nativo conserva un coeficiente de uno. Un margen corregido estrictamente mayor que cero indica pago para la tarea ficticia del organizador.

El proceso de desarrollo verificó los identificadores de los tokens, los resúmenes criptográficos del modelo y la entrada, y ambos logits antes de llamar a `residual.project` con las evidencias y las condiciones de elegibilidad existentes. `residual.forecast` recibe los 104 registros proyectados, en su orden original, y un diccionario con las etiquetas binarias de los 64 documentos de ajuste. Devuelve las predicciones privadas y el modelo ajustado a esos 64 documentos. Para cada predicción de ajuste se omiten todas las facturas de su proveedor. Las 32 facturas históricas y las ocho vistas PDF usan el modelo ajustado con los 64 registros completos. Cuatro vistas PDF corresponden a documentos históricos y otros dos PDF comparten proveedor con el conjunto de ajuste.

Se congela el resultado y se verifica su resumen criptográfico antes de leer las etiquetas de evaluación. `calibration_score.evaluate` recibe las predicciones congeladas y un diccionario que asocia el par (cohorte, documento) con su etiqueta binaria. `exposure.exposure_sensitivity` usa además la clasificación de exposición del proveedor que verificó el custodio. Las predicciones, los coeficientes, los identificadores individuales, el contenido de las facturas y los datos de pago se mantienen en el entorno privado. El valor de extracción ponderada 0.6625 corresponde al conjunto de los ocho PDF con la extracción corregida.

## Synthetic tests / Pruebas sintéticas

Run from this directory inside the development sandbox. Ejecútese desde este directorio en el entorno aislado de desarrollo.

```sh
python3 -B -m unittest discover -v
```

## Development result / Resultado de desarrollo

On the 32 historical structured invoices, balanced accuracy reached **0.6875**. On eight previously examined rendered PDFs it was **0.375**. The fitted correction held all four payable invoices and incorrectly approved one required hold. Weighted extraction **0.6625** gave a product of **0.2484375**, below **0.33125** with the existing all-hold decisions. The registered PDF criteria failed.

En las 32 facturas históricas con datos estructurados, la exactitud equilibrada alcanzó **0,6875**. En ocho PDF renderizados y examinados anteriormente fue **0,375**. La corrección retuvo las cuatro facturas pagables y aprobó por error una que requería retención. La extracción ponderada de **0,6625** dio un producto de **0,2484375**, inferior al **0,33125** que se obtiene manteniendo todas las retenciones existentes. Fallaron los criterios registrados para los PDF.

[Measured results and source fingerprints / Resultados y huellas del código fuente](provenance.json)
