# Printed layout candidates · Candidatos del documento impreso

## English

This offline experiment finds possible values for 15 invoice fields and records where they appear. It renders each page's visible crop box, then runs Tesseract on the full page in automatic and sparse modes and on two overlapping columns. Each candidate has a value, a heuristic rank score and one or more OCR lines. Each line identifies the page (starting at 1), the view, its text and its bounding box. Coordinates run from 0 to 1000 from the top left of the full page, in the order left, top, right, bottom.

The result lists up to 12 candidates per field. An empty list means the reader found no supporting span. A high rank can still identify the wrong party, date or amount. This step supplies evidence for a separate extraction model. It does not produce a payment disposition.

Use Python 3.11 or later, Poppler's `pdfinfo` and `pdftoppm`, and Tesseract with German, French, Italian and English language data. Put the PDF in an input directory and use a new JSON filename in a private output directory. Inputs may contain up to 10 pages and 32 MiB. The output includes source text and its input PDF's SHA-256.

## Español

Este experimento local busca valores posibles de 15 campos de una factura y registra dónde aparecen. Renderiza el área visible de cada página y aplica Tesseract a la página completa en dos modos, automático y texto disperso, y a dos columnas que se solapan. Cada candidato incluye su valor, una puntuación heurística y las líneas de OCR que lo sustentan. Cada línea identifica la página (a partir de 1), la vista, el texto y su rectángulo. Las coordenadas van de 0 a 1000 desde la esquina superior izquierda de la página completa, en el orden izquierda, arriba, derecha, abajo.

Cada campo contiene hasta 12 candidatos. Una lista vacía indica que el lector no encontró un fragmento que sustente un valor. Incluso un candidato en primera posición puede corresponder a otra parte, fecha o importe. El resultado sirve como evidencia para un modelo de extracción posterior y no incluye una decisión de pago.

Se necesitan Python 3.11 o posterior, `pdfinfo` y `pdftoppm` de Poppler y Tesseract con los idiomas alemán, francés, italiano e inglés. Guarde el PDF en la carpeta de entrada y elija un nombre JSON nuevo en una carpeta privada de salida. Se admiten hasta 10 páginas y 32 MiB. La salida contiene texto del documento y el SHA-256 del PDF de entrada.

## Commands · Comandos

From the entry repository root / Desde la raíz del repositorio de la solución

```sh
python3 ops/experiments/printed-layout/extract.py \
  --pdf "$INPUT_DIR/invoice.pdf" --output "$OUTPUT_DIR/candidates.json"
python3 -B -m unittest discover -s ops/experiments/printed-layout -v
```

The detector used in the development run can be identified by the SHA-256 of `candidates.py`. La huella SHA-256 de `candidates.py` identifica el detector usado en la prueba de desarrollo.

```text
ab9e8f76741443943cc0494c38064a9e6cef1734db6acf83ac31c544fede4e21
```

To use the repository's CPU image on a Linux worker, set `INPUT_DIR` and `OUTPUT_DIR` to existing absolute paths. To run the tests inside the container, replace the last two lines with `foster-entry:layout-base python3 -B -m unittest discover -s /work -v`.

Para usar la imagen de CPU del repositorio en un equipo Linux, defina `INPUT_DIR` y `OUTPUT_DIR` con rutas absolutas existentes. Para ejecutar las pruebas en el contenedor, sustituya las dos últimas líneas por `foster-entry:layout-base python3 -B -m unittest discover -s /work -v`.

```sh
docker build --target base -t foster-entry:layout-base .
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$PWD/ops/experiments/printed-layout,target=/work,readonly" \
  --mount "type=bind,source=$INPUT_DIR,target=/in,readonly" \
  --mount "type=bind,source=$OUTPUT_DIR,target=/out" \
  foster-entry:layout-base python3 -B /work/extract.py \
    --pdf /in/invoice.pdf --output /out/candidates.json
```

The tests create a fictional PDF with a visible invoice number and another reference covered by an opaque rectangle. They check which number the reader produces, its page and coordinates, and preservation of existing output files. All five tests passed on December 5, 2026 on Linux/amd64 with two Azure CPU cores, Poppler 24.02.0 and Tesseract 5.3.4.

Las pruebas crean un PDF ficticio con un número de factura visible y otra referencia cubierta por un rectángulo opaco. Comprueban el número obtenido, la página y sus coordenadas, y la conservación de los archivos de salida existentes. Las cinco pruebas pasaron el 5 de diciembre de 2026 en Linux/amd64 con dos núcleos de CPU de Azure, Poppler 24.02.0 y Tesseract 5.3.4.
