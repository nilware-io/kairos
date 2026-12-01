"""Build the Kairos research notes and their merged reading editions.

Input: articles/00-foundation.json and articles/P01.json ... P14.json.
Output: individual PDF/Markdown papers, a papers volume, a combined atlas volume,
and a manifest with page counts.  All figures remain vector ReportLab drawings.
"""
from __future__ import annotations

import argparse
import importlib
import json
import re
from html import escape, unescape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.graphics import renderPDF
from reportlab.graphics.shapes import Drawing
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, KeepTogether,
    Flowable, Table, TableStyle, CondPageBreak,
)
from pypdf import PdfReader, PdfWriter

import build_atlas as atlas


ROOT=Path(__file__).resolve().parent
INPUT=ROOT/"articles"
OUTPUT=ROOT/"output"
PAPERS=OUTPUT/"papers"
PAGE_W,PAGE_H=A4
LEFT=50
RIGHT=50
TOP=57
BOTTOM=49
WIDTH=PAGE_W-LEFT-RIGHT
INK=atlas.INK
MUTED=atlas.MUTED
TEAL=atlas.TEAL
PLATES={}
FIGURES={}


def initialize():
    global PLATES
    atlas.initialize()
    PAPERS.mkdir(parents=True,exist_ok=True)
    data=json.loads((ROOT/"atlas_content.json").read_text(encoding="utf-8-sig"))
    PLATES={str(p["id"]).zfill(2):p for p in data["plates"]}


def pstyle(kind="body"):
    base=dict(fontName="DVS",fontSize=10.3,leading=14.0,textColor=colors.HexColor(INK),
              spaceAfter=6.5,spaceBefore=0,allowWidows=0,allowOrphans=0,
              splitLongWords=True)
    changes={
        "title":dict(fontName="DVS-Bold",fontSize=23,leading=28,spaceAfter=8,keepWithNext=True),
        "subtitle":dict(fontSize=11.2,leading=15.5,textColor=colors.HexColor(TEAL),spaceAfter=13,keepWithNext=True),
        "meta":dict(fontSize=8.4,leading=11.6,textColor=colors.HexColor(MUTED),spaceAfter=8,keepWithNext=True),
        "abstract_head":dict(fontName="DVS-Bold",fontSize=10.4,leading=14.5,textColor=colors.HexColor(TEAL),spaceBefore=8,spaceAfter=5,keepWithNext=True),
        "abstract":dict(fontSize=10.0,leading=14.0,leftIndent=12,rightIndent=12,spaceAfter=9),
        "heading":dict(fontName="DVS-Bold",fontSize=12.5,leading=17.3,textColor=colors.HexColor(TEAL),spaceBefore=14,spaceAfter=6.5,keepWithNext=True),
        "subheading":dict(fontName="DVS-Bold",fontSize=10.3,leading=14.5,spaceBefore=8,spaceAfter=5,keepWithNext=True),
        "bullet":dict(fontSize=10.1,leading=14.2,leftIndent=13,firstLineIndent=-10,spaceAfter=5.5),
        "equation":dict(fontName="CMath",fontSize=12.0,leading=18.0,spaceAfter=0),
        "eqnum":dict(fontSize=8.0,leading=11.0,alignment=2,textColor=colors.HexColor(MUTED),spaceAfter=0),
        "eqnote":dict(fontSize=9.1,leading=12.7,leftIndent=9,rightIndent=7,spaceAfter=7.5,textColor=colors.HexColor(MUTED)),
        "caption":dict(fontSize=8.7,leading=12.0,textColor=colors.HexColor(MUTED),spaceBefore=6,spaceAfter=10),
        "reference":dict(fontSize=8.4,leading=11.6,spaceAfter=5),
        "url":dict(fontSize=7.5,leading=10.0,textColor=colors.HexColor(TEAL),spaceAfter=8.5),
        "algorithm":dict(fontSize=9.6,leading=13.4,leftIndent=10,rightIndent=10,spaceAfter=5.2),
    }
    base.update(changes.get(kind,{}))
    return ParagraphStyle("paper-"+kind,**base)


def clean(text):
    return atlas.fallback_xml(escape(str(text))).replace("\n","<br/>")


def para(text,kind="body"):
    return Paragraph(clean(text),pstyle(kind))


def text_items(value):
    if value is None:return []
    if isinstance(value,str):return [value]
    if isinstance(value,list):return [str(x) for x in value]
    return [str(value)]


def section_title(number,title):
    # Some authors supply already-numbered headings; normalize to one sequence.
    title=re.sub(r"^\s*\d+(?:\.\d+)*[.)]\s*", "", str(title))
    return f"{number}. {title}"


def short_header(text,width=WIDTH-58):
    text=str(text)
    while text and pdfmetrics.stringWidth(text,"DVS",7.3)>width:
        text=text[:-1]
    return text


def header_footer(c,doc):
    c.saveState()
    c.setFillColor(colors.HexColor(TEAL))
    c.rect(0,PAGE_H-6,PAGE_W,6,stroke=0,fill=1)
    c.setFillColor(colors.HexColor(MUTED))
    c.setFont("DVS",7.3)
    c.drawString(LEFT,PAGE_H-30,f"ΚΑΙΡΟΣ / {doc.paper_id}")
    c.drawRightString(PAGE_W-RIGHT,PAGE_H-30,short_header(doc.paper_title,WIDTH-90))
    c.setStrokeColor(colors.HexColor("#D8E3E8"))
    c.setLineWidth(.6)
    c.line(LEFT,36,PAGE_W-RIGHT,36)
    c.setFont("DVS",7.3)
    c.drawString(LEFT,23,f"{doc.paper_id} · τεχνικό άρθρο · 29 Νοεμβρίου 2026")
    c.drawRightString(PAGE_W-RIGHT,23,str(doc.page))
    c.restoreState()


class PaperDoc(BaseDocTemplate):
    def __init__(self,path,paper_id,title):
        super().__init__(str(path),pagesize=A4,leftMargin=LEFT,rightMargin=RIGHT,
                         topMargin=TOP,bottomMargin=BOTTOM,title=title,
                         author="Καιρός · τεχνική επεξεργασία",pageCompression=1,
                         allowSplitting=1)
        self.paper_id=paper_id
        self.paper_title=title
        self._headings=0
        frame=Frame(LEFT,BOTTOM,WIDTH,PAGE_H-TOP-BOTTOM,
                    leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0,id="body")
        self.addPageTemplates(PageTemplate(id="article",frames=[frame],onPage=header_footer))

    def afterFlowable(self,flowable):
        if isinstance(flowable,Paragraph) and flowable.style.name=="paper-heading":
            self._headings+=1
            key=f"{self.paper_id}-section-{self._headings}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(flowable.getPlainText(),key,level=0,closed=False)


class VectorFigure(Flowable):
    def __init__(self,drawing,width=WIDTH):
        Flowable.__init__(self)
        if not isinstance(drawing,Drawing):raise TypeError("Expected vector Drawing")
        self.drawing=drawing
        self.width=width
        self.height=width*drawing.height/drawing.width
        # A pathological aspect ratio must not create a flowable taller than a page.
        if self.height>340:
            self.width*=340/self.height
            self.height=340
        self.hAlign="CENTER"

    def wrap(self,availWidth,availHeight):
        return self.width,self.height

    def draw(self):
        self.canv.saveState()
        self.canv.scale(self.width/self.drawing.width,self.height/self.drawing.height)
        renderPDF.draw(self.drawing,self.canv,0,0)
        self.canv.restoreState()


def get_figure(figure_id):
    fid=str(figure_id).zfill(2)
    if fid not in PLATES:raise ValueError(f"Unknown atlas figure {figure_id}")
    if fid not in FIGURES:
        p=PLATES[fid]
        if p.get("plot"):
            module=importlib.import_module("atlas_plots")
            drawing=module.draw_plot(p["plot"])
        else:drawing=atlas.render_diagram(p["diagram"])
        if not isinstance(drawing,Drawing):raise TypeError(f"Figure {fid} is not vector Drawing")
        FIGURES[fid]=drawing
    return fid,FIGURES[fid],PLATES[fid]["title"]


def equation_flowables(eq,paper_id,number):
    if not eq.get("display"):raise ValueError(f"{paper_id}.{number} has no equation display")
    formula=Paragraph(eq["display"],pstyle("equation"))
    number_p=para(f"({paper_id}.{number})","eqnum")
    table=Table([[formula,number_p]],colWidths=[WIDTH-61,55],hAlign="LEFT")
    table.setStyle(TableStyle([
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("LEFTPADDING",(0,0),(0,-1),7),
        ("RIGHTPADDING",(0,0),(-1,-1),5),
        ("TOPPADDING",(0,0),(-1,-1),7),
        ("BOTTOMPADDING",(0,0),(-1,-1),7),
        ("BACKGROUND",(0,0),(-1,-1),colors.HexColor("#F4F8FA")),
        ("BOX",(0,0),(-1,-1),.3,colors.HexColor("#DEE9EE")),
    ]))
    pieces=[Spacer(1,4),table]
    if eq.get("note"):pieces.extend([Spacer(1,4),para(eq["note"],"eqnote")])
    else:pieces.append(Spacer(1,8))
    return KeepTogether(pieces)


def algorithm_flowables(algorithm):
    if not algorithm:return []
    items=text_items(algorithm)
    # Short algorithms stay as one block.  Long prose can break normally.
    blocks=[para("Διαδικασία","subheading")]
    for i,text in enumerate(items,1):
        prefix=f"{i}. " if len(items)>1 else ""
        blocks.append(para(prefix+text,"algorithm"))
    length=sum(len(x) for x in items)
    return [KeepTogether(blocks)] if length<1500 else blocks


def reference_flowables(references):
    if not references:return []
    story=[para("Βιβλιογραφία και πηγές","heading")]
    for ref in references:
        rid=ref.get("id","")
        title=ref.get("title","")
        url=ref.get("url","")
        label=f"[{rid}] {title}"
        if str(url).startswith(("https://","http://")):
            mark=f'<link href="{escape(url,quote=True)}" color="{TEAL}">{clean(label)}</link>'
            entry=[Paragraph(mark,pstyle("reference"))]
        else:entry=[para(label,"reference")]
        if ref.get("note"):entry.append(para(ref["note"],"reference"))
        entry.append(Spacer(1,3.5))
        story.append(KeepTogether(entry))
    return story


def section_table(data):
    headers=data["headers"]
    cells=[headers, *data["rows"]]
    weights=data.get("widths", [1] * len(headers))
    if any(len(row)!=len(headers) for row in cells) or len(weights)!=len(headers) or min(weights)<=0:
        raise ValueError("Table header, rows and widths must define the same columns")
    width=sum(weights)
    heading=ParagraphStyle("table-heading",fontName="DVS-Bold",fontSize=8.45,leading=10.55,textColor=colors.white)
    body=ParagraphStyle("table-body",fontName="DVS",fontSize=8.65,leading=11.4,textColor=colors.HexColor(INK),
                        splitLongWords=True)
    rows=[[Paragraph(clean(cell),heading if i==0 else body) for cell in row] for i,row in enumerate(cells)]
    grid=Table(rows,colWidths=[WIDTH*w/width for w in weights],repeatRows=1,hAlign="LEFT")
    grid.setStyle(TableStyle([
        ("VALIGN",(0,0),(-1,-1),"TOP"), ("BACKGROUND",(0,0),(-1,0),colors.HexColor(TEAL)),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F1F6F6")]),
        ("LINEBELOW",(0,0),(-1,-1),0.35,colors.HexColor("#C8DAD9")),
        ("LEFTPADDING",(0,0),(-1,-1),5), ("RIGHTPADDING",(0,0),(-1,-1),5),
        ("TOPPADDING",(0,0),(-1,-1),5), ("BOTTOMPADDING",(0,0),(-1,-1),5),
    ]))
    out=[CondPageBreak(75)]
    if data.get("title"):
        out.append(para(data["title"], "subheading"))
    out.extend((grid,Spacer(1,8)))
    if data.get("caption"):
        out.append(para(data["caption"],"caption"))
    return out


def build_story(data):
    paper_id=data["id"]
    genre = ("ΜΕΡΟΣ Α · ΚΑΝΟΝΙΣΤΙΚΗ ΠΡΟΔΙΑΓΡΑΦΗ" if paper_id == "K00" else "ΜΕΡΟΣ Β" if paper_id == "FUTURE" else "ΠΑΡΑΡΤΗΜΑ" if paper_id in ("R00", "L00", "OPEN")
             else "ΕΡΕΥΝΗΤΙΚΗ ΘΕΣΗ" if paper_id in {f"P{n}" for n in range(19,26)} else "ΤΕΧΝΙΚΟ ΑΡΘΡΟ")
    story=[para(f"{genre} {paper_id} · ΚΑΙΡΟΣ","meta"),para(data["title"],"title")]
    if data.get("subtitle"):story.append(para(data["subtitle"],"subtitle"))
    story.append(para("Στέφανος Κορνήλιος Μίτσης Ποιτίδης · Ο5γ · 1 Δεκεμβρίου 2026","meta"))
    if data.get("research_status"):
        story.append(para(data["research_status"], "meta"))
    if data.get("evidence_scale"):
        story.append(para(data["evidence_scale"], "meta"))
    story.append(para("Περίληψη","abstract_head"))
    for text in text_items(data.get("abstract","")):story.append(para(text,"abstract"))
    keywords=data.get("keywords",[])
    if keywords:
        if isinstance(keywords,str):words=keywords
        else:words=" · ".join(map(str,keywords))
        story.append(para("Λέξεις κλειδιά: "+words,"meta"))
    story.append(Spacer(1,6))
    eq_count=0;fig_count=0;seen_figures={}
    for secnum,sec in enumerate(data.get("sections",[]),1):
        story.append(CondPageBreak(62))
        story.append(para(section_title(secnum,sec["title"]),"heading"))
        for text in text_items(sec.get("paragraphs",[])):
            story.append(para(text))
        for tabular in sec.get("tables", []):
            story.extend(section_table(tabular))
        for eq in sec.get("equations",[]):
            eq_count+=1
            story.append(equation_flowables(eq,paper_id,eq_count))
        for text in text_items(sec.get("bullets",[])):
            story.append(para("• "+text,"bullet"))
        story.extend(algorithm_flowables(sec.get("algorithm")))
        for requested_id in sec.get("figure_ids",[]):
            fid,drawing,title=get_figure(requested_id)
            if fid in seen_figures:
                story.append(para(f"Βλ. σχήμα {seen_figures[fid]}.","caption"))
                continue
            fig_count+=1
            seen_figures[fid]=fig_count
            caption=f"Σχήμα {fig_count}. {title}. Αναπαραγωγή του διαγράμματος {fid} από τον Άτλαντα Καιρού· οι καμπύλες είναι σχηματικές, εκτός όπου σημειώνεται διαφορετικά."
            story.append(KeepTogether([Spacer(1,9),VectorFigure(drawing),para(caption,"caption")]))
    story.extend(reference_flowables(data.get("references",[])))
    return story,eq_count,fig_count


def write_markdown(data,path):
    out=[f"# {data['id']} · {data['title']}",data.get("subtitle",""),"## Περίληψη"]
    out.extend(text_items(data.get("abstract","")))
    keywords=data.get("keywords",[])
    if keywords:out.append("Λέξεις κλειδιά: "+(" · ".join(keywords) if isinstance(keywords,list) else str(keywords)))
    eq_count=0;fig_count=0;seen_figures={}
    for i,sec in enumerate(data.get("sections",[]),1):
        out.append("## "+section_title(i,sec["title"]))
        out.extend(text_items(sec.get("paragraphs",[])))
        for eq in sec.get("equations",[]):
            eq_count+=1
            out.append("$$\n"+eq["tex"].strip().strip("$")+"\n$$")
            out.append(f"({data['id']}.{eq_count}) "+eq.get("note",""))
        bullets=text_items(sec.get("bullets",[]))
        if bullets:out.append("\n".join("- "+x for x in bullets))
        if sec.get("algorithm"):
            steps=text_items(sec["algorithm"])
            out.extend(["### Διαδικασία","\n".join(f"{j}. {step}" for j,step in enumerate(steps,1))])
        for requested in sec.get("figure_ids",[]):
            fid=str(requested).zfill(2)
            if fid in seen_figures:
                out.append(f"Βλ. σχήμα {seen_figures[fid]}.")
                continue
            fig_count+=1
            seen_figures[fid]=fig_count
            out.append(f"![Σχήμα {fig_count}: {PLATES[fid]['title']}](../figures/{fid}.svg)")
            out.append(f"Σχήμα {fig_count}. {PLATES[fid]['title']}. Διάγραμμα {fid} του Άτλαντα Καιρού.")
    if data.get("references"):
        out.append("## Βιβλιογραφία και πηγές")
        for r in data["references"]:
            title=f"[{r.get('id','')}] {r.get('title','')}"
            if r.get("url"):title=f"[{title}]({r['url']})"
            out.append(title+" — "+r.get("note",""))
    path.write_text("\n\n".join(str(x) for x in out if x is not None)+"\n",encoding="utf-8")


def verify_glyphs(data):
    body_codes=set(pdfmetrics.getFont("DVS").face.charWidths)|set(pdfmetrics.getFont("CMath").face.charWidths)
    math_codes=set(pdfmetrics.getFont("CMath").face.charWidths)
    raw=json.dumps(data,ensure_ascii=False)
    missing={hex(ord(c)) for c in raw if not c.isspace() and ord(c) not in body_codes}
    equations=[unescape(re.sub(r"<[^>]+>","",e.get("display",""))) for s in data.get("sections",[]) for e in s.get("equations",[])]
    math_missing={hex(ord(c)) for text in equations for c in text if not c.isspace() and ord(c) not in math_codes}
    if missing or math_missing:
        raise ValueError(f"{data['id']} missing font coverage: text={sorted(missing)}, equations={sorted(math_missing)}")


def build_one(source):
    data=json.loads(source.read_text(encoding="utf-8-sig"))
    if not data.get("id"):raise ValueError(f"No article id in {source}")
    paper_id=str(data["id"])
    if not re.fullmatch(r"[A-Za-z0-9_.-]+",paper_id):raise ValueError(f"Unsafe article id: {paper_id}")
    verify_glyphs(data)
    story,eq_count,fig_count=build_story(data)
    pdf=PAPERS/f"{paper_id}.pdf"
    md=PAPERS/f"{paper_id}.md"
    doc=PaperDoc(pdf,paper_id,data["title"])
    doc.build(story)
    write_markdown(data,md)
    reader=PdfReader(str(pdf))
    texts=[p.extract_text() or "" for p in reader.pages]
    if any("\ufffd" in t for t in texts):raise ValueError(f"Replacement character in PDF {paper_id}")
    if not texts or any(len(t.strip())<20 for t in texts):raise ValueError(f"Empty PDF page in {paper_id}")
    return {"id":paper_id,"title":data["title"],"source":str(source),"pdf":str(pdf),"markdown":str(md),
            "pages":len(reader.pages),"equations":eq_count,"figures":fig_count,"size_bytes":pdf.stat().st_size,
            "text_characters":sum(map(len,texts)),"glyph_coverage":"passed"}


def merge_volumes(items):
    papers_path=OUTPUT/"kairos-papers.pdf"
    complete_path=OUTPUT/"kairos-complete.pdf"
    for target,with_atlas in [(papers_path,False),(complete_path,True)]:
        writer=PdfWriter()
        if with_atlas:
            atlas_path=OUTPUT/"kairos-atlas.pdf"
            if not atlas_path.exists():raise FileNotFoundError("Build kairos-atlas.pdf first")
            writer.append(str(atlas_path),outline_item="Άτλαντας διαγραμμάτων και εξισώσεων")
        for item in items:writer.append(item["pdf"],outline_item=f"{item['id']} · {item['title']}")
        writer.add_metadata({"/Title":"Καιρός · πλήρης τόμος" if with_atlas else "Καιρός · τεχνικά άρθρα",
                             "/Author":"Καιρός · τεχνική επεξεργασία"})
        with target.open("wb") as stream:writer.write(stream)
        writer.close()
    paper_pages=sum(i["pages"] for i in items)
    atlas_pages=len(PdfReader(str(OUTPUT/"kairos-atlas.pdf")).pages)
    actual_papers=len(PdfReader(str(papers_path)).pages)
    actual_complete=len(PdfReader(str(complete_path)).pages)
    if actual_papers!=paper_pages or actual_complete!=paper_pages+atlas_pages:
        raise ValueError("Merged volume page count mismatch")
    return {"papers_volume":str(papers_path),"papers_pages":actual_papers,
            "complete_volume":str(complete_path),"complete_pages":actual_complete,
            "atlas_pages":atlas_pages,"merge_order":"atlas, foundation, P01..P14"}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--only",nargs="+",help="Build selected source stems without merging; e.g. --only P01")
    args=parser.parse_args()
    initialize()
    if args.only:
        sources=[INPUT/(stem if stem.endswith(".json") else stem+".json") for stem in args.only]
    else:sources=[INPUT/"00-foundation.json"]+[INPUT/f"P{i:02d}.json" for i in range(1,15)]
    missing=[str(p) for p in sources if not p.exists()]
    if missing:raise FileNotFoundError("Missing article inputs: "+", ".join(missing))
    items=[];seen=set()
    for source in sources:
        item=build_one(source)
        if item["id"] in seen:raise ValueError("Duplicate article id "+item["id"])
        seen.add(item["id"]);items.append(item)
        print(json.dumps({"built":item["id"],"pages":item["pages"],"equations":item["equations"],"figures":item["figures"]}),flush=True)
    report={"articles":items,"article_count":len(items),"all_expected_papers":not bool(args.only),
            "vector_figures":True,"layout":"single column, 10.3pt body, numbered equations"}
    if not args.only:
        required={f"P{i:02d}" for i in range(1,15)}
        if not required.issubset(seen):raise ValueError("Expected article ids P01..P14")
        report.update(merge_volumes(items))
    manifest=PAPERS/("manifest-smoke.json" if args.only else "manifest.json")
    manifest.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="articles"},ensure_ascii=True),flush=True)


if __name__=="__main__":main()
