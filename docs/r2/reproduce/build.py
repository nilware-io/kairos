"""Rebuild the published Kairos r2 volume, individual PDFs and figures from editable inputs.

Run from any directory with Python 3.12+, pypdf, reportlab, numpy and Pillow:
    python -B reproduce/build.py
All files created by this entry point live in the extracted package's rebuilt directory.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
REGULAR_CANDIDATES = (
    Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/arial.ttf",
    Path("/Library/Fonts/Arial.ttf"),
    Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    Path("/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
)
BOLD_CANDIDATES = (
    REGULAR_CANDIDATES[0].with_name("arialbd.ttf"),
    Path("/Library/Fonts/Arial Bold.ttf"),
    Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    Path("/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
)
MATH_CANDIDATES = (
    REGULAR_CANDIDATES[0].with_name("cambria.ttc"),
    Path("/Library/Fonts/Cambria Math.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuMathTeXGyre.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
)


def choose_font(explicit, candidates, label):
    if explicit is not None:
        path = explicit.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{label} font file does not exist: {path}")
        return path
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"No {label} font found. Supply --{label}-font with a system TTF or TTC path.")


def setup_fonts(args):
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    regular = choose_font(args.regular_font, REGULAR_CANDIDATES, "regular")
    bold = choose_font(args.bold_font, BOLD_CANDIDATES, "bold")
    math = choose_font(args.math_font, MATH_CANDIDATES, "math")
    face = args.math_face_index if args.math_face_index is not None else int(math.name.lower() == "cambria.ttc")
    for name, path, index in (("DVS", regular, 0), ("DVS-Bold", bold, 0), ("CMath", math, face),
                              ("Arial", regular, 0), ("ArialBold", bold, 0), ("KairosMathNoteR2", regular, 0)):
        pdfmetrics.registerFont(TTFont(name, str(path), subfontIndex=index))
    pdfmetrics.registerFontFamily("DVS", normal="DVS", bold="DVS-Bold", italic="DVS", boldItalic="DVS-Bold")
    pdfmetrics.registerFontFamily("CMath", normal="CMath", bold="CMath", italic="CMath", boldItalic="CMath")
    ordinary = set(pdfmetrics.getFont("DVS").face.charWidths)
    heavy = set(pdfmetrics.getFont("DVS-Bold").face.charWidths)
    mathematical = set(pdfmetrics.getFont("CMath").face.charWidths)
    return {chr(c) for c in mathematical - (ordinary & heavy)}, (regular, bold, math)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def stage_inputs(stage, manifest):
    engine = HERE / "engine"
    # Work on a private source copy because the original renderers also emit caches
    # beside their Python modules. Published PDFs and editable source files are read only.
    required = (
        "build_atlas.py", "build_papers.py", "atlas_plots.py", "v2/build_edition.py", "v2/new_figures.py",
        "r2/volume.py", "r2/atlas_r2.py", "r2/editorial.py", "r2/inline_r2.py", "r2/p05_addition.py",
    )
    for name in required:
        destination = stage / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(engine / name, destination)
    oldmeta = stage / "v2/output/metadata"
    oldmeta.mkdir(parents=True)
    order = [row["id"] for row in manifest["items"] if row["id"] not in ("ATLAS", "CHANGES")]
    (oldmeta / "edition-manifest.json").write_text(json.dumps({"sequence": order}), encoding="utf-8")
    shutil.copyfile(PACKAGE / "metadata/graph.json", stage / "v2/graph.json")
    shutil.copyfile(PACKAGE / "experiment/experiment-results.json", stage / "v2/experiment-results.json")
    work = stage / "r2/work"
    (work / "papers").mkdir(parents=True)
    (work / "math-runtime").mkdir()
    # This canonical source is included directly in the volume; prototypo.md at
    # package root is its byte-identical distributable alias in this edition.
    source = PACKAGE / "sources/Καιρός πρωτότυπο r2.md"
    shutil.copyfile(source, work / "source-prototype-r2.md")
    shutil.copyfile(source, stage / "v2/prototypo.md")


def render_edited_papers(volume, atlas, math_backend):
    from reportlab.platypus import Paragraph
    import inline_r2

    bp = volume.bp
    bp.header_footer = volume.paper_frame
    bp.FIGURES = atlas.drawings()
    bp.PLATES = {fid: {"title": atlas.figure_title(fid)} for fid in volume.PLATE_IDS}
    bp.equation_flowables = math_backend.equation_flowables
    inline_r2.install(bp)
    def compact_and_caption(elements, paper_id):
        for item in elements:
            if isinstance(item, Paragraph) and item.style.name == "paper-caption":
                for fid, note in volume.FIGURE_NOTES.items():
                    if f"διαγράμματος {fid} " in item.text:
                        prefix = "οι καμπύλες είναι σχηματικές, εκτός όπου σημειώνεται διαφορετικά."
                        item.__init__(item.text.replace(prefix, note), item.style)
            if paper_id == "S03" and isinstance(item, Paragraph) and item.style.name == "paper-reference":
                item.style = copy.copy(item.style)
                item.style.spaceAfter = 2
            if getattr(item, "_content", None):
                compact_and_caption(item._content, paper_id)
    for paper_id in volume.ORDER:
        if paper_id == "SRC":
            with inline_r2.verbatim():
                volume.source_paper()
            continue
        # These JSON papers already contain r2 copy edits and the P05.10 addition.
        # Reapplying r1→r2 migrations would duplicate the section and change the input.
        source = PACKAGE / "papers" / f"{paper_id}.json"
        data = read_json(source)
        if data["id"] != paper_id:
            raise ValueError(f"Paper ID does not match {source.name}")
        volume.save_json(volume.RAW / f"{paper_id}.json", data)
        story, _, _ = bp.build_story(data)
        compact_and_caption(story, paper_id)
        bp.PaperDoc(volume.RAW / f"{paper_id}.pdf", paper_id, data["title"]).build(story)


def build(args):
    from pypdf import PdfReader
    out = PACKAGE / "rebuilt"
    out.mkdir(exist_ok=True)
    manifest = read_json(PACKAGE / "metadata/manifest.json")
    characters, fonts = setup_fonts(args)
    with tempfile.TemporaryDirectory(dir=out, prefix=".build-") as temporary:
        stage = Path(temporary)
        stage_inputs(stage, manifest)
        sys.path[:0] = [str(HERE / "math_backend"), str(stage / "r2"), str(stage)]
        import math_r2
        import build_atlas
        import volume
        import atlas_r2
        build_atlas.FALLBACK_CHARS = characters
        # Fonts and their fallback coverage have already been registered for this host.
        build_atlas.initialize = lambda: None
        volume.OUT = out
        volume.PARTS = out / "parts"
        volume.PARTS.mkdir(exist_ok=True)
        atlas_r2.FIGDIR = out / "figures"
        atlas_r2.MATH = math_r2
        atlas_r2.initialize()
        atlas_r2.DATA = read_json(PACKAGE / "atlas_content.json")
        atlas_r2.build_atlas()
        render_edited_papers(volume, atlas_r2, math_r2)
        volume.changes()
        volume.assemble()
        generated = read_json(volume.WORK / "manifest.json")
        shutil.copyfile(volume.WORK / "manifest.json", out / "manifest.json")
        # Same named standalone source as in the released volume.
        shutil.copyfile(out / "parts/SRC.pdf", out / "Kairos-r2-prototypo.pdf")
        final = PdfReader(out / "Kairos-r2.pdf")
        if generated["pages"] != len(final.pages):
            raise ValueError("Rebuilt volume page count disagrees with its own contents manifest.")
        compare = lambda m: [(r["id"],r["start_page"],r["end_page"]) for r in m["items"]]
        pagination_matches = compare(generated) == compare(manifest) and generated["figures"] == manifest["figures"]
        print(f"Rebuilt {len(final.pages)} pages, {len(generated['items'])} parts, {len(generated['figures'])} diagrams.")
        print("Published pagination:", "matches" if pagination_matches else "differs (use the rebuilt contents and folios).")
        print("Fonts: " + " / ".join(p.name for p in fonts))
        print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("regular", "bold", "math"):
        parser.add_argument(f"--{name}-font",type=Path,help=f"System {name} TTF/TTC path")
    parser.add_argument("--math-face-index",type=int,help="TTC face index (Cambria Math normally uses 1)")
    build(parser.parse_args())
