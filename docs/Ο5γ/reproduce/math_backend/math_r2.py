"""Offline genuine KaTeX typesetting with embedded-font vector PDF assets.

Public interfaces:
  prepare_equations([{tex,maxwidth,font_size,display}, ...])
  get_asset(tex,maxwidth=430,font_size=11,display=True)
  equation_drawing(...), measure_equation(...), draw_equation(...)
  equation_flowables(eq,paper_id,number)

Unknown TeX or unreadable sizing fails. There is no unformatted-text fallback.
"""
from __future__ import annotations
from pathlib import Path
from html import escape
import hashlib
import os
import json
import re
import subprocess
import sys
from itertools import combinations

from reportlab.graphics.shapes import Drawing, Rect
from reportlab.graphics import renderPDF
from reportlab.platypus import Flowable, KeepTogether, Spacer, Table, TableStyle, Paragraph
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ASSETDIR=HERE/"assets"
INDEX=ASSETDIR/"index.json"
WIDTH=501.2756
BODY="KairosMathNoteR2"
_CACHE=None
sys.path.insert(0,str(HERE))
from vector_pdf_r2 import draw_pdf


class TeXError(ValueError):pass


def initialize():
    ASSETDIR.mkdir(parents=True,exist_ok=True)
    if BODY not in pdfmetrics.getRegisteredFontNames():
        # The full publication registers its chosen prose font first.
        # A standalone cache check needs only ASCII equation labels.
        from reportlab.pdfbase.pdfmetrics import Font
        pdfmetrics.registerFont(Font(BODY,"Helvetica","WinAnsiEncoding"))


def _read_index():
    records=json.loads(INDEX.read_text(encoding="utf-8")) if INDEX.exists() else {}
    for record in records.values():
        relative=Path(record["pdf"])
        if relative.is_absolute() or re.match(r"^[A-Za-z]:",str(relative)):
            raise TeXError("Portable equation index must contain relative paths")
        resolved=(ASSETDIR/relative).resolve()
        if not resolved.is_relative_to(ASSETDIR.resolve()):
            raise TeXError("Equation PDF must remain inside the asset directory")
        record["pdf"]=str(resolved)
    return records


def _cache():
    global _CACHE
    if _CACHE is None:_CACHE=_read_index()
    return _CACHE


def _write_index(records):
    portable={}
    for key,record in records.items():
        record=dict(record)
        record["pdf"]=Path(record["pdf"]).resolve().relative_to(ASSETDIR.resolve()).as_posix()
        portable[key]=record
    temporary=INDEX.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(portable,ensure_ascii=False,indent=2),encoding="utf-8")
    temporary.replace(INDEX)


def presentation_tex(tex):
    """Translate verbal labels while preserving variables, named environments and conventional mathematical notation."""
    import re
    # Short Greek labels keep subscripts within the width of inline expressions.
    labels = dict(
        ready="ετ", next="επόμ", ref="αναφ", new="νέο", old="παλ", start="αρχ",
        content="περ", commit="δέσμ", rec="αν", recall="ανάκλ", tick="κτ",
        budget="προϋπ", year="έτος", time="χρ", vis="οπ", text="κειμ", mem="μν",
        read="ανάγν", emit="εκπ", slot="θυρ", signal="σήμ", recon="ανακ", audio="ήχ",
        command="εντ", decode="αποκ", device="συσκ", phase="φ", ang="γων", vocab="λεξ",
        eff="εν", op="πρ", feasible="εφ", transfer="μετ", restart="επαν", stack="στοίβα",
        cal="βαθμ", unit="μον", observed="παρατ", resource="πόρ", query="ερ", obs="παρ",
        allow="άδ", measure="μέτρ", run="εκτ", total="ολ", queue="ουρ", meta="μετα",
        pred="πρόβλ", loc="τοπ", proc="επεξ", out="έξ", after="μετά", before="πριν",
        allowed="επιτρ", replay="επανάλ", anchor="αναφ", deep="βαθ", shallow="ρηχ",
        accept="αποδ", base="βάσ", num="αριθ", mix="μεικ", event="συμβ", real="πραγμ",
        synthetic="συνθ", speak="ομιλ", pulse="παλμ", breath="αναπν", active="ενεργ",
        arrive="άφιξ", history="ιστ", check="έλεγ", prune="κλάδ", recent="πρόσφ",
        coupling="σύζ", head="κεφ", gate="πύλ", fill="πλήρ", reader="αναγν", additional="πρόσθ",
        context="συμφρ", checks="έλεγχ", risk="κίνδ", candidate="υποψ", route="δρομ",
        valid="έγκ", proto="πρωτ", expanded="επεκτ", internal="εσωτ", finish="πέρ",
        rev="αναθ", window="παρ", request="αίτ", validated="ελεγμ", resume="συνέχ",
        adapter="προσαρμ", dense="πυκν", tests="δοκ", exit="έξ", position="θέσ", raw="αρχ",
        grow="αύξ", task="εργ", graph="γράφ", solver="λύτ", heads="κεφ", reserved="δεσμ",
        output="έξ", parents="γον", causal="αιτ", cens="λογοκρ", test="δοκ", arr="άφ",
        tokens="μονάδες", anchors="αναφ", int="εσωτ", on="εντός", off="εκτός",
        softmax="ΕΚ", Attn="Π", Att="Π", MHA="ΠΚΠ", FFN="ΔΠΤ", LN="ΚΣ", PE="ΚΘ",
        Concat="συνέν", clip="περικ", norm="νόρμα", diag="διαγ", rank="βαθμ", blockdiag="κατά ομάδες διαγ",
        CE="ΔΕ", CV="ΣΜ", Cal="βαθμ", sg="σταθ", logit="λογιστ", PLV="ΣΦ", ReLU="ΘΜ",
        NLL="ΑΛΠ", PPL="ΠΠ", RMS="ΡΜΤ", LoRA="ΠΧΒ", KV="ΚΤ", in_="είσ", sh="ρηχ",
        otherwise="αλλιώς",turnState="σειρά ομιλίας",dep="εξαρτ",sat="κορ"
    )
    labels["in"]="είσ"
    # Protect formula operators, period abbreviations and already translated typography.
    tex=tex.replace(r"\text{in comparator}",r"\text{στη σύγκριση}")
    tex=tex.replace(r"\mathrm{only\ if}",r"\text{μόνον αν}")
    tex=tex.replace(r"\mathrm{iff}",r"\iff").replace(r"\text{-a.s.}",r"\text{ σχεδόν βέβαια}")
    tex=tex.replace(r"\text{or}",r"\text{ή}").replace(r"\mathrm{or}",r"\text{ή}")
    tex=tex.replace(r"\mathrm{if}",r"\text{αν}").replace(r"\text{if }",r"\text{αν }").replace(r"\text{for }",r"\text{για }")
    tex=tex.replace(r"\mathrm{Re}",r"\Re").replace(r"\mathrm{Im}",r"\Im")
    tex=tex.replace(r"\mu\epsilon\tau\acute\alpha",r"\text{μετά}").replace(r"\pi\rho\iota\nu",r"\text{πριν}")
    pattern=r"\\(mathrm|operatorname|text)\{([A-Za-z]+)\}|(?<![a-zA-Z\\])([A-Za-z]{2,})(?![a-zA-Z])"
    def sub(m):
        word=m.group(2) or m.group(3)
        if word not in labels:
            return m.group()
        body=r"\text{"+labels[word]+"}"
        if m.group(1)=="operatorname":
            return r"\mathop{"+body+r"}\nolimits "
        return body
    return re.sub(pattern,sub,tex)


def _key(tex,maxwidth,font_size,display):
    tex=presentation_tex(tex)
    parts=[tex,round(float(maxwidth),2),round(float(font_size),3),bool(display)]
    if display:parts.append("balanced-lines-v2")
    spec=json.dumps(parts,ensure_ascii=False)
    return hashlib.sha256(spec.encode("utf-8")).hexdigest()[:24]


def _split_tex(tex,mode):
    """Break only outside braces, scalable delimiters and TeX environments."""
    tokens=re.findall(r"\\[A-Za-z]+|\\.|[{}]|.",tex,re.S)
    depth=left=env=0;parts=[];current=[]
    for token in tokens:
        if token=="{":depth+=1
        elif token=="}":depth-=1
        elif token==r"\left":left+=1
        elif token==r"\right":left-=1
        elif token==r"\begin":env+=1
        elif token==r"\end":env-=1
        at_top=depth==0 and left==0 and env==0
        if at_top and token in (r"\quad",r"\qquad"):
            if "".join(current).strip():parts.append("".join(current).strip());current=[]
            continue
        current.append(token)
        if at_top and (token==";" or (mode=="commas" and token==",")):
            parts.append("".join(current).strip());current=[]
    if "".join(current).strip():parts.append("".join(current).strip())
    return [p for p in parts if p]


def tex_variants(tex,display=True):
    result=[{"tex":tex,"lines":1}]
    if not display:return result
    for mode in ("spaces","commas"):
        parts=_split_tex(tex,mode)
        if len(parts)>1:
            for count in range(2,min(len(parts),6)+1):
                choices=[]
                for cuts in combinations(range(1,len(parts)),count-1):
                    bounds=(0,)+cuts+(len(parts),)
                    rows=[r"\quad ".join(parts[bounds[i]:bounds[i+1]]) for i in range(count)]
                    choices.append((max(map(len,rows)),rows))
                # Prefer balanced layouts; the browser makes the actual width decision.
                for _,rows in sorted(choices,key=lambda x:x[0])[:5]:
                    variant=r"\begin{aligned}"+r"\\".join("&"+p for p in rows)+r"\end{aligned}"
                    if variant not in [r["tex"] for r in result]:
                        result.append({"tex":variant,"lines":len(rows)})
    return result


def prepare_equations(requests):
    """Batch-populate genuine KaTeX PDF assets, returning metadata in input order."""
    initialize();cache=_cache();normalized=[];missing={}
    for request in requests:
        tex=request["tex"];width=round(float(request.get("maxwidth",430)),2)
        size=round(float(request.get("font_size",11)),3);display=bool(request.get("display",True))
        key=_key(tex,width,size,display)
        rec={"key":key,"tex":tex,"presentation_tex":presentation_tex(tex),"maxwidth":width,"font_size":size,"display":display}
        normalized.append(rec)
        asset=cache.get(key)
        if asset and Path(asset["pdf"]).exists():continue
        rec["variants"]=tex_variants(rec["presentation_tex"],display);missing[key]=rec
    if missing:
        if os.environ.get("KAIROS_MATH_REBUILD") != "1":
            examples=", ".join(list(missing)[:3])
            raise TeXError(f"Cache-only math: {len(missing)} missing equation key(s): {examples}. "
                           "See math_backend/README.md for explicit regeneration. "
                           "No browser or external process was launched.")
        records=list(missing.values())
        batch=hashlib.sha256("".join(missing).encode()).hexdigest()[:16]
        base=ASSETDIR/f"batch-{batch}"
        files={name:str(base.with_suffix(ext)) for name,ext in [("html",".html"),("pdf",".pdf"),("metadata",".meta.json")]}
        payload={"requests":records,**files}
        req=base.with_suffix(".request.json")
        req.write_text(json.dumps(payload,ensure_ascii=False),encoding="utf-8")
        proc=subprocess.run([os.environ.get("KAIROS_NODE","node"),str(HERE/"katex_batch.cjs"),str(req)],capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=180)
        if proc.returncode:
            raise TeXError("KaTeX batch failed:\n"+proc.stdout+"\n"+proc.stderr)
        metas=json.loads(Path(files["metadata"]).read_text(encoding="utf-8"))
        from pypdf import PdfReader, PdfWriter
        reader=PdfReader(files["pdf"])
        # Chromium can append a default-size empty page after named @page media.
        # Remove only trailing pages with literally no content stream.
        if len(reader.pages)>len(metas):
            extras=list(reader.pages[len(metas):])
            if all(p.get_contents() is None or not p.get_contents().get_data().strip() for p in extras):
                writer=PdfWriter()
                for page in list(reader.pages)[:len(metas)]:writer.add_page(page)
                temporary=Path(files["pdf"]).with_suffix(".trim.pdf")
                with temporary.open("wb") as f:writer.write(f)
                temporary.replace(files["pdf"])
                reader=PdfReader(files["pdf"])
        if len(reader.pages)!=len(metas):
            raise TeXError(f"Equation pagination mismatch: {len(reader.pages)} pages for {len(metas)} equations")
        for meta,page in zip(metas,reader.pages):
            meta["pdf"]=files["pdf"]
            # Browser page boxes can round a fraction of a point: use physical dimensions.
            meta["width"]=float(page.mediabox.width)
            meta["height"]=float(page.mediabox.height)
            if meta["baseline_from_top"] is not None:
                meta["baseline_from_bottom"]=meta["height"]-meta["baseline_from_top"]
            meta.setdefault("engine","stock KaTeX, native embedded-font vector PDF")
            cache[meta["key"]]=meta
        # Merge concurrent pre-population without dropping another caller's assets.
        disk=_read_index()
        disk.update(cache);cache.update(disk)
        _write_index(cache)
    return [cache[r["key"]] for r in normalized]


def get_asset(tex,maxwidth=430,font_size=11,display=True):
    return prepare_equations([{"tex":tex,"maxwidth":maxwidth,"font_size":font_size,"display":display}])[0]


def equation_drawing(tex,maxwidth=430,font_size=11):
    asset=get_asset(tex,maxwidth,font_size,True)
    d=Drawing(asset["width"],asset["height"])
    marker=Rect(0,0,asset["width"],asset["height"],fillColor=None,strokeColor=None)
    def callback(node,canvas=None,renderer=None):
        if canvas is None or not hasattr(canvas,"_doc"):
            raise TeXError("KaTeX vector assets require PDF rendering; do not silently export empty equation SVGs")
        draw_pdf(canvas,asset["pdf"],0,0,asset["width"],asset["height"],page_index=asset["page_index"])
    marker._drawTimeCallback=callback
    d.add(marker)
    d._math_r2=asset
    return d


def measure_equation(tex,maxwidth=430,font_size=11):
    a=get_asset(tex,maxwidth,font_size,True)
    return float(maxwidth),a["height"]


def draw_equation(c,tex,x,top,maxwidth,maxheight=None,font_size=11):
    a=get_asset(tex,maxwidth,font_size,True)
    if maxheight is not None and a["height"]>maxheight:
        raise TeXError(f"Equation requires {a['height']:.2f} pt, available {maxheight:.2f}")
    draw_pdf(c,a["pdf"],x,top-a["height"],a["width"],a["height"],page_index=a["page_index"])
    return a["height"]


class EquationFlowable(Flowable):
    def __init__(self,tex,maxwidth=430,font_size=11):
        super().__init__();self.tex=tex;self.maxwidth=maxwidth;self.font_size=font_size;self.asset=None
    def wrap(self,availWidth,availHeight):
        self.asset=get_asset(self.tex,min(self.maxwidth,availWidth),self.font_size,True)
        self.width=min(self.maxwidth,availWidth);self.height=self.asset["height"]
        return self.width,self.height
    def draw(self):
        a=self.asset
        draw_pdf(self.canv,a["pdf"],0,0,a["width"],a["height"],page_index=a["page_index"])


def equation_flowables(eq,paper_id,number,width=WIDTH,font_size=11):
    """Returns KeepTogether, matching build_papers.equation_flowables."""
    initialize();tex=eq.get("tex")
    if not tex:raise TeXError(f"{paper_id}.{number} has no TeX source")
    numberstyle=ParagraphStyle("mathnumber",fontName=BODY,fontSize=8,leading=11,alignment=2,textColor=HexColor("#536B79"))
    notestyle=ParagraphStyle("mathnote",fontName=BODY,fontSize=8.5,leading=11.6,textColor=HexColor("#536B79"))
    formula=EquationFlowable(tex,width-80,font_size)
    num=Paragraph(escape(f"({paper_id}.{number})"),numberstyle)
    table=Table([[formula,num]],colWidths=[width-61,55],hAlign="LEFT")
    table.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(0,-1),7),("RIGHTPADDING",(0,0),(-1,-1),5),("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),("BACKGROUND",(0,0),(-1,-1),HexColor("#F4F8FA")),("BOX",(0,0),(-1,-1),.3,HexColor("#DEE9EE"))]))
    pieces=[Spacer(1,4),table]
    if eq.get("note"):
        # The publication installs inline_r2 on build_papers.para.  Keep notes on
        # that original path so their style and inline mathematical layout agree.
        bp=sys.modules.get("build_papers")
        note=bp.para(eq["note"],"eqnote") if bp is not None else Paragraph(escape(eq["note"]),notestyle)
        pieces.extend([Spacer(1,4),note])
    else:pieces.append(Spacer(1,8))
    return KeepTogether(pieces)


if __name__=="__main__":
    from verify_cache import main
    main()
