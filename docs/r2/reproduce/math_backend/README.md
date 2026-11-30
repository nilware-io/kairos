# Portable equation backend

The frozen publication is reproduced using generated, native-vector PDF equation assets. It does **not** need Node.js, KaTeX, Chrome, Chromium, browser downloads, network access, application installations, or standalone math font files. Python and the two packages in `requirements.txt` are sufficient for this backend. The full publication build has additional prose/figure dependencies described by its own instructions.

```sh
python -m pip install -r requirements.txt
python verify_cache.py --output equation-check.pdf --report equation-check.json
```

The verifier checks the supplied file hashes, every equation key, relative-path resolution, PDF page dimensions, and nonempty vector content. It disables external processes and deliberately requests an absent equation to check that cache-only mode fails clearly. The optional PDF demonstrates all cached equations through the same ReportLab vector embedding API used by the publication.

`assets/index.json` resolves every `pdf` value relative to `assets/`, never to the original workstation. `assets/equations.pdf` contains only the required publication math pages, with container metadata replaced. The requested widths, sizes, display/inline mode, line breaks, and inline baselines remain in the index. Repacking preserves the equation page content and embedded mathematical font resources; it does not require the original runtime. The cache includes the final numbered displays, diagram formulas, and the active inline dictionary. Inline dictionary entries are retained even when a particular paragraph does not use them, because the prose renderer prepares that dictionary as one batch.

`math_r2.py` exposes the original public API: `prepare_equations`, `get_asset`, `equation_drawing`, `measure_equation`, `draw_equation`, `EquationFlowable`, and `equation_flowables`. Add this directory to `sys.path` before importing the publication modules. Set `atlas_r2.MATH = math_r2` explicitly: the historical atlas initializer otherwise loads its adjacent source backend. The publication should register its prose font as `KairosMathNoteR2` before use. Standalone checks use PDF's built-in Helvetica for ASCII hash labels only; all equation glyphs come from the cached PDFs. No standalone proprietary font is included.

## Changed or new equations

A cache miss is an error by default. No raw-text equation fallback is used and no browser is started implicitly. For a deliberate regeneration, install the **public** packages locally in this directory:

```sh
npm install
npx playwright install chromium
python rebuild_requests.py new-requests.json
```

On Linux, Playwright may require its documented browser system dependencies. `KAIROS_CHROMIUM` may point to an explicitly chosen compatible Chromium executable; otherwise Playwright uses the Chromium it installed. `KAIROS_NODE` may identify an alternative Node executable. No browser executable or npm dependency tree is distributed with this archive. The rendering process uses only a local HTML document and local package CSS/fonts. KaTeX's `trust` option is false; unknown TeX commands remain errors. Greek prose labels use an explicit Unicode text allowance.

An input file is a JSON array, for example:

```json
[{"tex":"\\int_0^t r(s)\\,ds", "maxwidth":421.28, "font_size":11, "display":true}]
```

For programmatic generation, set `KAIROS_MATH_REBUILD=1` before calling the API. Existing keys are reused; only absent keys are generated. Work on a copy when changing the research edition. Regeneration changes the index and intentionally invalidates its frozen checksum; the original manifest describes the distributed edition, not the edited derivative. Archive the resulting `package-lock.json`, browser version, and updated assets for your derivative. Rebuilding with a different browser or installed Greek fallback font can change text metrics and page breaks, so exact vector preservation uses the frozen assets. A newly installed stock backend is a regeneration route, not a claim of byte-identical publication PDFs.

The stock package route is specified using the public KaTeX and Playwright APIs. Its fresh npm/browser installation was not exercised in the restricted build environment. The cache-only path and relocation test were exercised. No private app bundle, signed executable, extracted KaTeX runtime, CSS/font directory, or binary dependency is included.

Official references: [KaTeX Node usage](https://katex.org/docs/node), [KaTeX API](https://katex.org/docs/api), [KaTeX release history](https://github.com/KaTeX/KaTeX/blob/main/CHANGELOG.md), [Playwright library](https://playwright.dev/docs/library), [Playwright browser installation](https://playwright.dev/docs/browsers).
