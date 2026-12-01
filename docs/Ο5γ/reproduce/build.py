"""Build Kairos Ο5γ from its editable paper, atlas, prototype and vector sources."""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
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


def render_edited_papers(volume, atlas, math_backend, package):
    from reportlab.platypus import Paragraph
    import inline_r2

    bp = volume.bp
    import volume_o5g
    bp.header_footer = lambda c, doc: volume_o5g.paper_frame(volume, c, doc)
    bp.FIGURES = atlas.drawings()
    bp.PLATES = {fid: {"title": atlas.figure_title(fid)} for fid in volume.PLATE_IDS}
    bp.equation_flowables = math_backend.equation_flowables
    baseline_clean = bp.clean
    targets = re.compile(r"(?<!\w)(N09|N1[0-9]|N2[0-8]|R00|L00|P1[5-9]|P2[0-6]|K00)(?!\w)")
    def linked_text(text):
        escaped = baseline_clean(text)
        if inline_r2.VERBATIM:
            return escaped
        return targets.sub(lambda m: f'<link href="kairos-o5g:{m[0]}">{m[0]}</link>', escaped)
    bp.clean = linked_text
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
                volume_o5g.source_paper(volume, package)
            continue
        # These JSON papers already contain r2 copy edits and the P05.10 addition.
        # Reapplying r1→r2 migrations would duplicate the section and change the input.
        source = package / "papers" / f"{paper_id}.json"
        data = read_json(source)
        if data["id"] != paper_id:
            raise ValueError(f"Paper ID does not match {source.name}")
        for ref in data.get("references", []):
            if ref.get("id") in ("S1","S2"):
                ref["title"] = atlas.EDITOR.SOURCE_TITLES[ref["id"]]
        volume.save_json(volume.RAW / f"{paper_id}.json", data)
        story, _, _ = bp.build_story(data)
        compact_and_caption(story, paper_id)
        bp.PaperDoc(volume.RAW / f"{paper_id}.pdf", paper_id, data["title"]).build(story)

def stage_engine(stage, package, edition):
    engine = package / "reproduce/engine"
    shutil.copytree(engine, stage, dirs_exist_ok=True)
    old_meta = stage / "v2/output/metadata"
    old_meta.mkdir(parents=True, exist_ok=True)
    order = [item["id"] for item in edition["items"] if item["id"] not in ("ATLAS", "ACK", "CHANGES")]
    (old_meta / "edition-manifest.json").write_text(json.dumps({"sequence": order}), encoding="utf-8")
    shutil.copyfile(package / "metadata/graph.json", stage / "v2/graph.json")
    shutil.copyfile(package / "experiment/experiment-results.json", stage / "v2/experiment-results.json")
    work = stage / "r2/work"
    (work/"papers").mkdir(parents=True)
    (work/"math-runtime").mkdir()
    return order


def build(args):
    from pypdf import PdfReader
    import volume_o5g
    import atlas_o5g
    import author_statements
    package = args.package.resolve()
    out = (args.output or package / "rebuilt").resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out/"parts").mkdir(exist_ok=True)
    (out/"figures").mkdir(exist_ok=True)
    edition = read_json(package / "metadata/manifest.json")
    data = read_json(package / "metadata/o5g-figures.json")
    plates = data["plates"] if isinstance(data,dict) else data
    characters, fonts = setup_fonts(args)
    with tempfile.TemporaryDirectory(dir=out, prefix=".build-") as temp:
        stage = Path(temp)
        order = stage_engine(stage, package, edition)
        scripts = package / "reproduce"
        sys.path[:0] = [str(scripts/"math_backend"), str(stage/"r2"), str(stage), str(scripts)]
        import math_r2
        import build_atlas
        import volume
        import atlas_r2
        diagram_script = scripts / "gamma_figures.py"
        extension = atlas_r2.module_from_file("kairos_edition_o5g_figures", diagram_script)
        build_atlas.FALLBACK_CHARS = characters
        build_atlas.initialize = lambda: None
        atlas_r2.FIGDIR = out/"figures"
        atlas_r2.MATH = math_r2
        atlas_r2.initialize()
        atlas_r2.DATA = read_json(package/"atlas_content.json")
        atlas_r2.EDITOR.SOURCE_TITLES.update({r["id"]:r["title"] for r in atlas_r2.DATA["references"] if r["id"] in ("S1","S2","S3")})
        atlas_o5g.install(atlas_r2, package, plates, extension.drawings())
        volume.PLATE_IDS = list(atlas_r2.drawings())
        for item in plates:
            volume.FIGURE_NOTES[item["id"]] = "το σχήμα περιγράφει πρόταση και τον αντίστοιχο έλεγχο."
        atlas_r2.build_atlas()
        render_edited_papers(volume, atlas_r2, math_r2, package)
        statements = read_json(package / "metadata/author-statements.json")
        (volume.RAW / "ACK.pdf").write_bytes(author_statements.draw_statements(volume, statements))
        volume_o5g.changes(volume,read_json(package/"metadata/o5g-changes.json"))
        manifest = volume_o5g.assemble(volume,out,order,args.contents_directory)
        public_papers = {"ATLAS", "F00", "C00", "P17", "P18", "V00", "T00", "S01", "S02", "S03"} | {f"P{i:02d}" for i in range(1, 15)}
        author_statements.build_standalones(volume, out, manifest, public_papers, statements)
    pdf = PdfReader(out/"Kairos-O5g.pdf")
    if len(pdf.pages) != manifest["pages"]:
        raise ValueError("Published count disagrees with physical PDF pages.")
    print(f"{manifest['pages']} pages · {len(manifest['items'])} parts · {len(manifest['figures'])} diagrams.")
    print("Fonts: " + " / ".join(font.name for font in fonts))
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=PACKAGE, help="Root of the editable research package")
    parser.add_argument("--output", type=Path, help="Default: PACKAGE/rebuilt")
    parser.add_argument("--contents-directory", default="parts", choices=("parts","papers"),
                        help="Where contents.pdf will find its individual article files")
    for name in ("regular","bold","math"):
        parser.add_argument(f"--{name}-font", type=Path, help=f"System {name} TTF/TTC path")
    parser.add_argument("--math-face-index",type=int,help="Cambria Math normally uses face 1.")
    build(parser.parse_args())


