# Foster · Technical report / Informe técnico

**Challenge** — Artificialy, HackApertus Basel, 4–5 December 2026.

**Team / Equipo** — Foster.

[Watch the 59.72-second demo / Ver la demostración de 59,72 segundos](https://foster-web.yellowstone-914a0bea.swedencentral.azurecontainerapps.io/demo/foster-demo.mp4) · [Technical report PDF / Informe técnico en PDF](Foster_Report.pdf)

## Objective / Objetivo

Accounts-payable staff need to read the fields printed on each invoice and decide whether to pay it or refer it to a person. The challenge provides 400 labeled training PDFs and 200 test PDFs in German, French, Italian and English. Its reference database represents the fictional Elsinore company. A printed error must be transcribed accurately so the decision can account for it.

El equipo de cuentas por pagar necesita leer los datos impresos y decidir si paga la factura o la deriva a revisión. El reto incluye 400 PDF de entrenamiento etiquetados y 200 de prueba en alemán, francés, italiano e inglés. La base de referencia representa a la empresa ficticia Elsinore. El sistema debe reproducir los errores impresos para poder evaluarlos al decidir.

## Deployment and model / Despliegue y modelo

The offline deployment runs the page reader, GPU inference service and SQLite lookup within an operator-controlled Linux environment. The documented container mounts the inputs and model weights read-only, has no external network interface and uses numeric loopback for both model calls. Poppler rasterizes the visible crop area of each page. Tesseract reads the pixels with the four language packs. This choice avoids treating hidden or covered PDF text as a printed observation.

El despliegue sin conexión ejecuta el lector de páginas, la inferencia en GPU y las consultas SQLite dentro del entorno Linux del operador. El contenedor monta las entradas y los pesos en modo de solo lectura. Las dos llamadas al modelo utilizan la interfaz de bucle local. Poppler rasteriza el área visible de cada página y Tesseract reconoce los píxeles con los cuatro paquetes de idiomas, incluso cuando el PDF conserva texto oculto bajo una redacción.

Both requests use the released `swiss-ai/Apertus-v1.5-8B` revision `1519de0ae7f3d114879291810a58259966f64c99` with Transformers 5.24.0 and bitsandbytes 0.48.2 NF4 double quantization. The server validates the pinned files, selects BF16 on supported GPUs and FP32 otherwise, uses greedy generation and constrains the opening token to a JSON brace. Poppler, Tesseract, and SQLite support the model with document reading and reference checks. Build-time dependencies and the model snapshot can be staged before deploying to an isolated site. The Azure worker is a separate development configuration that reads and checkpoints to the team's private Blob storage.

Ambas peticiones emplean la revisión indicada de Apertus 8B con cuantización NF4 doble, generación voraz y una llave de apertura obligatoria. La inferencia usa BF16 cuando la GPU lo admite y FP32 en los demás casos. Antes de desplegar en una instalación aislada se pueden preparar las dependencias y el modelo. La variante de desarrollo en Azure lee y conserva los resultados en el almacenamiento privado del equipo.

### Two offline GPU rehearsals / Dos ensayos sin conexión en GPU

On December 5, 2026, the first offline Brev RTX A6000 rehearsal accepted neither of two team-authored PDFs. A replay showed the model returned `CHE` where the schema required the two-letter issuer country `CH`. With the repaired entry at `3a7f5d2e0da4`, both invoices completed OCR, ledger lookup and local Apertus 8B inference. Foster correctly recommended paying one and holding the other. Both full extraction objects differed from their references. The verifier retained no per-field counts. The container had only a loopback network interface, and both temporary hosts were deleted. Sponsor-site acceptance remains outstanding. [Aggregate proof](ops/offline-synthetic-proof.json) · [Reproduction steps](ops/offline-synthetic-run.md)

El 5 de diciembre de 2026, el primer ensayo sin conexión en una RTX A6000 de Brev no aceptó ninguno de los dos PDF creados por el equipo. Al repetir la petición, el modelo devolvió `CHE` para el país del emisor, aunque el esquema exigía `CH`. Con la revisión corregida `3a7f5d2e0da4`, ambas facturas completaron el OCR, la consulta al registro y la inferencia local con Apertus 8B. Foster recomendó correctamente pagar una y retener la otra. Las dos extracciones completas diferían de sus referencias. El verificador no conservó el número de aciertos por campo. El contenedor solo disponía de la interfaz de bucle local y se eliminaron ambos servidores temporales. Queda pendiente la aceptación en las instalaciones del patrocinador. [Resultados verificados](ops/offline-synthetic-proof.md) · [Instrucciones de reproducción](ops/offline-synthetic-run.md)

## Evidence and decision / Evidencia y decisión

The first model call receives visible page text and the required fields. Its eight top-level groups cover the invoice number, issue and due dates, issuer, payment details, subtotal, total and currency. Unreadable values may be null. A separate evidence check suppresses an issuer UID that cannot be attributed to the supplier on the visible page. The registry supplies flags for known vendors, name/IBAN/UID discrepancies, blacklist matches and possible earlier payment. A second Apertus call receives the extraction and flags and returns `pay` or `not_pay`.

La primera petición recibe el texto visible y el esquema. Devuelve número de factura, fechas, emisor, datos de pago, base imponible, total y moneda. Los valores ilegibles pueden ser nulos. Una comprobación independiente suprime el identificador fiscal si la página no permite atribuirlo al proveedor. El registro aporta señales sobre proveedores, identidad, IBAN, bloqueos y posibles pagos anteriores. La segunda petición de Apertus decide entre pagar y retener.

The Azure Blob batch worker retries an invalid extraction by field group, then by individual field if the group fails. If a field response still fails validation, Apertus selects a value from visible OCR spans or explicitly returns null. For an unlisted value, it selects an OCR line and quotes the exact text, which the worker checks against that line. If the original disposition is invalid, Apertus chooses between `pay` and `not_pay` using the extraction and ledger flags. The worker counts the actual model calls and tokens for each invoice.

El ejecutor por lotes de Azure Blob vuelve a pedir una extracción inválida por grupos de campos y, si falla un grupo, campo por campo. Si un campo sigue sin validarse, Apertus elige un valor entre los fragmentos visibles del OCR o devuelve un nulo explícito. Para un valor ausente de la lista, el modelo selecciona una línea y cita el texto exacto, que el ejecutor comprueba en esa línea. Si la decisión inicial es inválida, Apertus elige entre `pay` y `not_pay` a partir de la extracción y las señales del registro. El ejecutor cuenta las llamadas reales al modelo y los tokens de cada factura.

The prompts treat all invoice strings as evidence. The model cannot issue SQL, access tools or initiate payments. The parser bounds document size, OCR time, page count and model response size. The checkpoint worker records input hashes, page numbers, model revision, token counts, lookup flags and completion status. Its separate collector checks each row against the original input before writing a candidate.

Los textos de las facturas se tratan como evidencia. El modelo devuelve datos y una decisión de clasificación. La lectura de SQLite utiliza consultas prefijadas. El ejecutor limita el tamaño del documento, las páginas y el tiempo y volumen de respuesta. El verificador contrasta las huellas, el modelo, las páginas y la clasificación de cada fila con los datos de origen.

## Evaluation / Evaluación

The official scorer computes weighted printed-field extraction accuracy multiplied by balanced decision accuracy. Two prior team-authored PDF controls exercised this OCR, model and ledger path using the released 8B weights. In the first, it matched all 15 evaluated leaves and correctly held payment. In the second, it matched 13 of 15 and incorrectly held a payable invoice. It missed the supplier UID and populated an unprinted country. These are two controlled cases. They supply no population estimate for the competition. Reproduction commands and the pinned organizer scorer are in [the entry README](README.md). The team workbench revision and the scorer revision appear in [the provenance notice](NOTICE).

La métrica oficial multiplica la precisión ponderada de extracción por la exactitud equilibrada de la decisión. En dos controles previos creados por el equipo se utilizó el recorrido completo de OCR, modelo y registro. En el primero se acertaron los 15 campos evaluados y la retención. En el segundo se acertaron 13 de 15 campos y se retuvo por error una factura pagadera. El modelo omitió el identificador del proveedor e inventó el país. La muestra permite examinar estos errores concretos. Las instrucciones y el evaluador oficial están disponibles en [el README](README.md), y las revisiones de origen, en [NOTICE](NOTICE).

On 5 December 2026, Ubuntu 24.04 validation in Azure Container Registry build `dt3x` passed all 37 organizer scorer tests, 21 offline processing tests, seven HTTP service tests and four checkpoint collector tests. The service tests use a test backend. The four collector tests generate their own invoices and answers to check audit behavior. Competition inference and leaderboard evaluation are separate measurements.

El 5 de diciembre de 2026, la compilación `dt3x` en Ubuntu 24.04 superó las 37 pruebas del evaluador oficial, 21 del procesamiento de documentos, siete del servicio HTTP y cuatro del verificador de resultados. Las pruebas HTTP usan un backend de prueba y las del verificador generan sus propios datos. La inferencia del concurso y la clasificación de Kaggle se evalúan por separado.

### Private adapter release / Publicación privada de los adaptadores

The private Foster-One model repository contains the H200 BF16 and T4 NF4 research decision adapters at revision `1f28be7efe9697707d856f32a9e059b1c0295251`. An authenticated download verified all 10 release files (69,436 bytes). Judges need the owner to grant access. The Kaggle submission used the unadapted Apertus 8B model. [Foster-One on Hugging Face (private)](https://huggingface.co/winsortf/foster-one)

El repositorio privado de Foster-One contiene los dos adaptadores experimentales de decisión, H200 BF16 y T4 NF4, en la revisión `1f28be7efe9697707d856f32a9e059b1c0295251`. Mediante una descarga autenticada se verificaron los 10 archivos de la publicación (69.436 bytes). El jurado necesita que la persona propietaria le conceda acceso. El envío a Kaggle utilizó Apertus 8B sin adaptar. [Foster-One en Hugging Face (privado)](https://huggingface.co/winsortf/foster-one)

### Decision adapters / Adaptadores de decisión

Grouping the 400 labeled invoices by supplier yielded 322 training invoices and 78 validation invoices. Reformatting each training example once produced 644 training prompts. On an H200, a 4,097-parameter Foster-One adapter trained on 32 separate team-authored synthetic cases. On 16 synthetic cases from four held-out issuers, its base model got 10 decisions right and the adapter got 11. Gemini 4 Carbon and Gemini Decision 1 each got 16 right in development comparisons restricted to the same synthetic evidence.

Agrupar las 400 facturas por proveedor produjo 322 facturas de entrenamiento y 78 de validación. Al cambiar el formato una vez por factura de entrenamiento se obtuvieron 644 ejemplos. En una H200 se entrenó un adaptador Foster-One de 4097 parámetros con 32 casos sintéticos creados por el equipo. En 16 casos sintéticos de cuatro proveedores reservados, el modelo base acertó 10 decisiones y el adaptador, 11. Gemini 4 Carbon y Gemini Decision 1 acertaron las 16 en comparaciones de desarrollo con las mismas evidencias sintéticas.

A separate adapter trained on a T4 using 64 sponsor examples from 48 issuers. On 32 English-language cases from 14 held-out issuers, the base model correctly approved 16/16 payable cases and held 2/16 required holds, for 18/32 overall. The adapter correctly approved 10/16 and held 7/16, for 17/32 overall. The inputs were labeled fields and registry evidence. A competition score also requires extracting fields from the original PDFs. [Public T4 experiment receipt](https://foster-web.yellowstone-914a0bea.swedencentral.azurecontainerapps.io/evidence/decision-controls/organizer-t4.json)

Otro adaptador se entrenó en una T4 con 64 ejemplos del patrocinador de 48 proveedores. En 32 casos en inglés de otros 14 proveedores, el modelo base aprobó correctamente 16 de 16 casos pagaderos y retuvo 2 de 16 casos que debían retenerse, con 18 de 32 aciertos. El adaptador aprobó correctamente 10 de 16 y retuvo 7 de 16, con 17 de 32 aciertos. Los datos de entrada incluían los campos etiquetados y las comprobaciones del registro. La puntuación del concurso también requiere extraer los campos de los PDF originales.
