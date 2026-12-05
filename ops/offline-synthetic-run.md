# Two synthetic invoices on an offline GPU · Dos facturas sintéticas en una GPU sin conexión

[Measured GPU result · Resultado medido en GPU](offline-synthetic-proof.md) · [Machine-readable receipt · Comprobante JSON](offline-synthetic-proof.json)

Use a dedicated Ubuntu x86-64 host with the `docker compose` plugin, the NVIDIA container runtime and a CUDA-capable GPU. The verified host had 12 logical CPUs and 62.8 GiB of memory. Compose caps the service at eight CPUs and sets its memory limit to `56G`. Use a Bash shell on the GPU host, with access to its local Docker daemon and `sudo` for the UID-owned output. Start in the entry repository. The commands export the exact source commit under rehearsal into a fresh workspace and use that copy for the build and Compose. Before disconnecting, build the runtime image and stage the publisher's `swiss-ai/Apertus-v1.5-8B` files for revision `1519de0ae7f3d114879291810a58259966f64c99`. The checkpoint directory must contain the 14 regular files listed in `selfhost/checkpoint.json`, readable by UID 65534. The service verifies their sizes and SHA-256 hashes before becoming healthy.

Use un servidor Ubuntu x86-64 dedicado con el complemento `docker compose`, el entorno de contenedores de NVIDIA y una GPU compatible con CUDA. El servidor verificado tenía 12 CPU lógicas y 62,8 GiB de memoria. Compose limita el servicio a ocho CPU y fija el límite de memoria en `56G`. Use la misma sesión de Bash en el servidor GPU, con acceso a su Docker local y a `sudo` para leer la salida del usuario del contenedor. Inicie la sesión en el repositorio del proyecto. Las órdenes exportan la revisión exacta del ensayo a un directorio nuevo para compilar y ejecutar Compose. Antes de desconectar el servidor, compile la imagen y copie los 14 archivos del modelo en la revisión indicada. El usuario 65534 debe poder leerlos. El servicio verifica los tamaños y las huellas SHA-256 antes de aceptar solicitudes.

### Prepare the model, image and fixtures · Preparar el modelo, la imagen y las facturas

Set `MODEL_SOURCE` to the absolute directory containing the downloaded model. Copying the manifest-listed files into `SNAPSHOT` also supports publisher caches containing symlinks. The generator creates two one-page PDFs, an SQLite ledger, and a private answer file alongside the inputs. One invoice has a registered supplier and matching payment details. The other supplier appears on the blocklist.

Asigne a `MODEL_SOURCE` la ruta absoluta del modelo descargado. Los archivos del manifiesto se copian a `SNAPSHOT`, incluso si la caché del proveedor usa enlaces simbólicos. El generador crea dos PDF de una página, un registro SQLite y un archivo privado de respuestas separado de la entrada. La primera factura corresponde a un proveedor registrado con datos de pago coincidentes. El segundo proveedor figura en la lista de bloqueo.

```bash
set -euo pipefail
umask 077
unset DOCKER_CONTEXT DOCKER_TLS_VERIFY DOCKER_CERT_PATH
export DOCKER_HOST=unix:///var/run/docker.sock
REPO=$(pwd -P)
SOURCE_COMMIT=3a7f5d2e0da44034139cb1fc1f45c631f8b5ab9305bd651914102ffb029be264
WORK=$(mktemp -d /var/tmp/foster-invoices.XXXXXXXX)
ENTRY="$WORK/entry"
mkdir -m 0700 "$ENTRY"
git -C "$REPO" archive --format=tar "$SOURCE_COMMIT" | tar -x -C "$ENTRY"
# Docker COPY preserves these modes. / Docker COPY conserva estos permisos.
find "$ENTRY" -type d -exec chmod 0755 {} +
find "$ENTRY" -type f -exec chmod a+r {} +
cd "$ENTRY"
MODEL_SOURCE=/absolute/path/to/pinned-apertus-snapshot
MODEL_SOURCE=$(realpath -e -- "$MODEL_SOURCE")
printf 'Source commit / Revisión: %s\n' "$SOURCE_COMMIT"
printf '%s  %s\n' \
  4183f78be471f5758118ba5955a4c207c523696fd4e93ca7b0992bbb35ebba0c tests/generate_synthetic_invoices.py \
  267c7c5bc55ea0b30c6f2148bf0a8c172143524ee112d8cec6fa9ebbb59705e4 selfhost/checkpoint.json | sha256sum -c -
docker build --target runtime --tag foster-entry:runtime "$ENTRY"
IMAGE_ID=$(docker image inspect --format '{{.Id}}' foster-entry:runtime)

export SNAPSHOT="$WORK/model"
mkdir -m 0755 "$SNAPSHOT"
python3 - "$MODEL_SOURCE" "$SNAPSHOT" <<'PYMODELS'
import json, os, subprocess, sys
from pathlib import Path
source, dest = map(Path, sys.argv[1:])
files = json.loads(Path('selfhost/checkpoint.json').read_bytes())['files']
assert len(files) == 14
for name, entry in files.items():
    assert Path(name).name == name and (source / name).stat().st_size == entry['size']
    subprocess.run(['cp', '--dereference', '--reflink=auto', '--', source / name, dest / name], check=True)
    os.chmod(dest / name, 0o444)
PYMODELS
python3 -B "$ENTRY/tests/generate_synthetic_invoices.py" --output "$WORK/fixtures"
export DATA="$WORK/fixtures/data" PRIVATE="$WORK/output" FOSTER_PORT=8128
sudo install -d -m 0700 -o 65534 -g 65534 "$PRIVATE"
PROJECT="foster-synthetic-$(python3 -c 'import uuid; print(uuid.uuid4().hex)')"
compose=(docker compose --env-file /dev/null -p "$PROJECT" -f "$ENTRY/docker-compose.yml")
```

### Start the service and process the two IDs · Iniciar el servicio y procesar las dos facturas

The inspection checks the running container's image, mount paths, read/write permissions, GPU reservation and network mode. The probe then runs inside the container and checks which interfaces and CUDA devices it can actually see. The ID-only CSV selects the two PDFs. Expected answers stay on the host.

La inspección comprueba la imagen del contenedor en ejecución, los montajes, sus permisos, la GPU reservada y el modo de red. La segunda comprobación enumera las interfaces y los dispositivos CUDA desde dentro del contenedor. El CSV de identificadores selecciona los dos PDF. Las respuestas esperadas permanecen en el servidor.

```bash
trap '"${compose[@]}" down --timeout 10' EXIT
"${compose[@]}" up --detach --no-build --pull never --wait --wait-timeout 1100 invoice
CID=$("${compose[@]}" ps -q invoice)
python3 - "$CID" "$IMAGE_ID" <<'PY'
import json, os, subprocess, sys
inspect = json.loads(subprocess.check_output(['docker', 'inspect', sys.argv[1]]))[0]
host = inspect['HostConfig']
assert inspect['Image'] == sys.argv[2] and inspect['State']['Health']['Status'] == 'healthy'
assert host['NetworkMode'] == 'none' and not host['PortBindings'] and not host['Privileged']
assert any(d['Driver'] == 'nvidia' and d['Count'] == 1 for d in host['DeviceRequests'])
data = os.environ['DATA']
expected = {'/model': (os.environ['SNAPSHOT'], False), '/output': (os.environ['PRIVATE'], True),
            '/data/test': (data + '/test', False), '/data/submission.csv': (data + '/submission.csv', False),
            '/data/elsinore.sqlite': (data + '/elsinore.sqlite', False)}
assert len(inspect['Mounts']) == len(expected)
assert {m['Destination']: (m['Source'], m['RW']) for m in inspect['Mounts'] if m['Type'] == 'bind'} == expected
print(json.dumps({'image_id': inspect['Image'], 'network_mode': host['NetworkMode'], 'verified_mounts': len(expected)}))
PY
"${compose[@]}" exec -T invoice python3 - <<'PY'
import json, os, torch
interfaces = sorted(os.listdir('/sys/class/net'))
assert interfaces == ['lo'] and os.getuid() == 65534 and os.getgid() == 65534
assert not os.path.exists('/opt/foster/tests/generate_synthetic_invoices.py')
assert os.getenv('HF_HUB_OFFLINE') == '1' and os.getenv('HF_HUB_DISABLE_TELEMETRY') == '1'
assert os.getenv('FOSTER_APERTUS_ENDPOINT') == 'http://127.0.0.1:8128/v1/chat/completions'
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
print(json.dumps({'interfaces': interfaces, 'uid': os.getuid(), 'gpu': torch.cuda.get_device_name(0)}))
PY
"${compose[@]}" exec -T invoice python3 offline/run.py --pdf-dir /data/test \
  --ledger /data/elsinore.sqlite --ids /data/test/ids.csv --output-dir /output/compose-run
```

### Check the private result and release the GPU · Verificar el resultado privado y liberar la GPU

The audit reports the observed OCR page count, accepted rows, correct payment decisions, exact extraction matches, and output hashes. The expected dispositions are one `pay` and one `not_pay`. Acceptance records completion of both inference stages. The whole-object count uses Python's standard JSON comparison. For future runs, `exact_synthetic_field_matches` counts exact matches out of two for each of the 15 extraction fields. Text retains its case and spacing, numbers retain their decimal precision, and two explicit nulls match. A missing field or invalid structure fails the audit. The sponsor's score separately normalizes values, averages the address parts and weights the fields.

La auditoría informa del número de páginas procesadas por OCR, las filas aceptadas, las decisiones y extracciones correctas y las huellas de salida. La respuesta prevista es `pay` para una factura y `not_pay` para la otra. El estado `accepted` indica que la factura completó las dos etapas de inferencia. El recuento de objetos completos usa la comparación estándar de JSON en Python. En futuras ejecuciones, `exact_synthetic_field_matches` contará los aciertos exactos sobre dos para cada uno de los 15 campos. Se respetan las mayúsculas y los espacios, los números conservan su precisión decimal y dos nulos explícitos coinciden. Si falta un campo o la estructura es inválida, la auditoría falla. La métrica del patrocinador normaliza los valores, promedia los componentes de la dirección y pondera los campos.

```bash
sudo python3 -I -B - "$WORK/fixtures" "$PRIVATE/compose-run" "$ENTRY/offline" <<'PY'
import csv, hashlib, json, sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
def audit_error(kind, error, traceback):
    print('Audit failed. Check the private inputs and receipt locally.', file=sys.stderr)
sys.excepthook = audit_error
sys.path.insert(0, sys.argv[3])
from adapter import SHAPE, _load, validate_extraction
fixtures, run = map(Path, sys.argv[1:3])
def leaf_values(value, shape, prefix=''):
    if not isinstance(value, dict) or value.keys() != shape.keys():
        raise ValueError('Incomplete or unexpected extraction structure.')
    for name, child in shape.items():
        path = prefix + name
        if isinstance(child, dict):
            yield from leaf_values(value[name], child, path + '.')
        else:
            yield path, value[name]
def extraction_fields(row):
    raw = row['extraction']
    validate_extraction(_load(raw))
    # Compare the original values, retaining the precision of JSON decimals.
    return dict(leaf_values(json.loads(raw, parse_float=Decimal), SHAPE))
def rows(path, columns=('id', 'extraction', 'disposition')):
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == list(columns)
        return list(reader)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
receipt = json.loads((run / 'receipt.json').read_bytes())
manifest = json.loads((fixtures / 'fixture-manifest.json').read_bytes())
fixture_files = {'data/test/ids.csv', 'data/test/doc-c00000000001.pdf', 'data/test/doc-c00000000002.pdf',
                 'data/elsinore.sqlite', 'data/submission.csv', 'expected.csv'}
assert set(manifest['sha256']) == fixture_files
assert all(sha(fixtures / name) == expected for name, expected in manifest['sha256'].items())
assert receipt['manifest_sha256'] == sha(fixtures / 'data/test/ids.csv')
assert receipt['ledger_sha256'] == sha(fixtures / 'data/elsinore.sqlite')
truth, predictions = rows(fixtures / 'expected.csv'), rows(run / 'predictions.csv')
audit = [json.loads(s) for s in (run / 'provenance.jsonl').read_text().splitlines()]
ids = [r['id'] for r in rows(fixtures / 'data/test/ids.csv', ('id',))]
assert ids == ['doc-c00000000001', 'doc-c00000000002']
assert Counter(r['disposition'] for r in truth) == {'pay': 1, 'not_pay': 1}
assert all(p['disposition'] in ('pay', 'not_pay') for p in predictions)
assert len(ids) == len(set(ids)) == receipt['rows'] == 2
assert all([r['id'] for r in group] == ids for group in (truth, predictions, audit))
assert receipt['cohort'] == 'held_out_ids' and receipt['model'] == 'swiss-ai/Apertus-v1.5-8B'
for row in audit:
    assert row['pdf_sha256'] == manifest['sha256']['data/test/' + row['id'] + '.pdf']
counts = dict(Counter(r['status'] for r in audit))
assert counts == receipt['status_counts'] == {'accepted': 2}
hashes = {name: sha(run / name) for name in ('predictions.csv', 'provenance.jsonl')}
assert hashes['predictions.csv'] == receipt['predictions_sha256']
assert hashes['provenance.jsonl'] == receipt['provenance_sha256']
accepted = [r for r in audit if r['status'] == 'accepted']
assert all(r['pages'] == [{'page': 1, 'source': 'ocr'}] and isinstance(r['lookup'], dict) and r['lookup']
           and isinstance(r['supplier_uid'], dict) for r in accepted)
field_matches = Counter()
for prediction, answer in zip(predictions, truth):
    actual, expected = extraction_fields(prediction), extraction_fields(answer)
    for field in expected:
        field_matches[field] += actual[field] == expected[field]
assert len(field_matches) == 15
print(json.dumps({'rows': len(ids), 'status_counts': counts, 'accepted_ocr_pages': len(accepted),
    'accepted_with_ledger_lookup': len(accepted), 'predictions_sha256': hashes['predictions.csv'],
    'provenance_sha256': hashes['provenance.jsonl'], 'fixture_manifest_sha256': sha(fixtures/'fixture-manifest.json'),
    'ledger_sha256': receipt['ledger_sha256'], 'ids_sha256': receipt['manifest_sha256'],
    'correct_synthetic_dispositions': sum(p['disposition'] == t['disposition'] for p,t in zip(predictions, truth)),
    'exact_synthetic_extractions': sum(json.loads(p['extraction']) == json.loads(t['extraction'])
                                       for p,t in zip(predictions, truth)),
    'exact_synthetic_field_matches': field_matches}, sort_keys=True))
PY
"${compose[@]}" down --timeout 10
trap - EXIT
label="label=com.docker.compose.project=$PROJECT"
test -z "$(docker ps -aq --filter "$label")"
test -z "$(docker network ls -q --filter "$label")"
test -z "$(docker volume ls -q --filter "$label")"
```

Leave the source directory with `cd "$REPO"`. Keep `$WORK` in private storage for review. If retention is unnecessary, remove only the directory created above using `sudo rm -r -- "$WORK"` in the same shell. Release the dedicated cloud GPU through its provider after checking the aggregate result.

Salga del directorio de código con `cd "$REPO"`. Conserve `$WORK` en almacenamiento privado para su revisión. Si no necesita guardarlo, elimine únicamente el directorio creado arriba con `sudo rm -r -- "$WORK"` desde la misma sesión. Libere la GPU dedicada en su proveedor después de comprobar el resultado agregado.
