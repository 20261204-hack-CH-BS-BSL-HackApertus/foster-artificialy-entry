# Offline invoice rehearsal · Ensayo de facturas sin conexión

On 5 December 2026, the team ran two independently authored one-page invoices through the published Docker Compose entrypoint on a hosted NVIDIA RTX A6000. One synthetic invoice should be paid and the other withheld. The answer file stayed on the host. The runner received the PDFs, a fixture ledger and an ID-only list.

El 5 de diciembre de 2026, el equipo procesó dos facturas ficticias de una página mediante la orden publicada de Docker Compose en una NVIDIA RTX A6000 alojada en la nube. Una factura debía pagarse y la otra retenerse. Las respuestas permanecieron en el servidor. El lector recibió los PDF, un registro de proveedores sintético y una lista de identificadores.

| Observed result · Resultado observado | Original | Repaired · Corregido |
| --- | ---: | ---: |
| Invoices completing both model stages · Facturas que completaron ambas etapas | 0/2 | **2/2** |
| Accepted copies with OCR and a ledger lookup · Facturas aceptadas con OCR y consulta al registro | 0/2 | 2/2 |
| Correct payment decisions · Decisiones de pago correctas | — | **2/2** |
| Exact full JSON extractions · Extracciones JSON completas exactas | — | **0/2** |
| Runner exit code · Código de salida | 2 | 0 |

The original runner rejected both extractions and produced no CSV. A replay of its original prompt on the same two PDFs identified the rejected field. Apertus returned `CHE` for `issuer.address.country`, where the schema requires `CH`. It returned `CHF` for currency in both cases. The repaired service asked the resident model to reread the printed evidence when validation failed. It wrote both output rows in the requested order. The verifier compared the full parsed objects and dispositions to the answer file. It recorded no per-field match counts. These measurements cover two synthetic invoices on a hosted GPU. Acceptance on the sponsor’s physical premises remains open.

El lector original rechazó ambas extracciones y no generó un CSV. Al repetir su instrucción original sobre los mismos PDF se identificó el campo rechazado. Apertus devolvió `CHE` en `issuer.address.country`, donde el esquema exige `CH`. Devolvió `CHF` como moneda en ambos casos. Cuando falló la validación, el servicio corregido pidió al modelo ya cargado que releyera los datos impresos. Generó ambas filas en el orden solicitado. El verificador contrastó los objetos JSON completos y las decisiones con el archivo de respuestas. El comprobante conserva los aciertos por objeto completo, sin recuentos por campo. Estas mediciones corresponden a dos facturas sintéticas en una GPU alojada en la nube. La aceptación en las instalaciones del patrocinador sigue pendiente.

## Execution record · Registro de ejecución

The corrected driver ran from 07:15:32 to 07:18:32 UTC. The host used Ubuntu 22.04.5, Docker 29.9.3 and Compose 5.7.1. The service verified 14 files totaling 18,440,292,771 bytes for `swiss-ai/Apertus-v1.5-8B` revision `1519de0ae7f3d114879291810a58259966f64c99`. It ran PyTorch `2.8.0+cu126` with CUDA 12.6. Inside the running container, the verifier saw one GPU, UID 65534 and only the loopback interface `lo`. Docker reported `network_mode: none` and the five required mounts. The verifier also checked that the host-side fixture generator was absent from the image.

El ensayo corregido se ejecutó de 07:15:32 a 07:18:32 UTC con Ubuntu 22.04.5, Docker 29.9.3 y Compose 5.7.1. El servicio verificó los 14 archivos del modelo, con un total de 18.440.292.771 bytes. Dentro del contenedor, el verificador detectó una GPU, el UID 65534 y solo la interfaz de bucle local `lo`. Docker confirmó `network_mode: none` y los cinco montajes previstos. El verificador también comprobó que el generador de facturas permanecía fuera de la imagen.

| Artifact · Artefacto | Identity · Identidad |
| --- | --- |
| Original source · Código original | `db9c415256ff64d5b82ad8a5acafe9a015c76be93a671fe3e3a53ee6cca3f82b` |
| Original Docker image ID · Imagen Docker original | `sha256:c18a9f5198492b12a2be397b786dd3cc67615f88bf3d8819f4216624ed8bbf78` |
| Repaired source · Código corregido | `3a7f5d2e0da44034139cb1fc1f45c631f8b5ab9305bd651914102ffb029be264` |
| Repaired Docker image ID · Imagen Docker corregida | `sha256:c91edff30f5140113de9e9034cdae8c4b28c745844cc707891a1bb8afb9f6efd` |
| Synthetic input manifest · Manifiesto de las entradas sintéticas | `93ec83a94b5b74940e3c16e5fd9c7202b37796f35b1afc9af334ee3acec511b6` |
| Allowlisted JSON receipt · Comprobante JSON agregado | `3b43b1f3d7eb499293e1cb9bc3d1d24f75d0e388dab54fb76d55dca206a1e025` |

Both runs removed their Compose containers, networks, volumes and temporary image tags. Brev confirmed the first host absent at 06:40:36 UTC and the second at 07:19:18 UTC. From request to verified removal, the intervals were 42 minutes 44 seconds and 22 minutes 41 seconds. At the quoted $0.684 per hour, these intervals give estimated compute costs of $0.487 and $0.259 respectively. The provider invoice was unavailable. In a separate Azure Linux AMD64 run, `dtf6`, all 208 CPU tests passed at the repaired source revision.

Ambas ejecuciones retiraron sus contenedores, redes, volúmenes y etiquetas temporales de imagen. Brev confirmó la retirada del primer servidor a las 06:40:36 UTC y la del segundo a las 07:19:18 UTC. Transcurrieron 42 minutos y 44 segundos y 22 minutos y 41 segundos desde las solicitudes hasta la retirada verificada. La tarifa anunciada de 0,684 USD por hora da unos costes de cómputo estimados de 0,487 y 0,259 USD. La factura del proveedor no estaba disponible. En una ejecución aparte de Azure para Linux AMD64, `dtf6`, la revisión corregida superó las 208 pruebas de CPU.

[Reproduce the rehearsal · Reproducir el ensayo](offline-synthetic-run.md) · [Aggregate JSON receipt · Comprobante JSON agregado](offline-synthetic-proof.json)
