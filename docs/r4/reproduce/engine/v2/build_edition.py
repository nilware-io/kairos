"""Build the compositional Kairos edition without mutating edition 1.

Run from any directory with the same Python dependencies as build_papers.py.
All generated documents and the distribution ZIP are confined to v2/output.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import zipfile
from html import escape
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
V2=Path(__file__).resolve().parent
OUT=V2/"output"
PAPERS=OUT/"papers"
FIGURES=OUT/"figures"
META=OUT/"metadata"
sys.path.insert(0,str(BASE))

import build_papers as bp
import build_atlas as ba
from reportlab.graphics import renderSVG
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Spacer, CondPageBreak, PageTemplate, Frame
from pypdf import PdfReader, PdfWriter


FIELDS=("input","output","state","units","precondition","invariant","removal","consequence","counterexample","test")
FIELD_LABELS={"input":"Είσοδος","output":"Έξοδος","state":"Κατάσταση",
              "units":"Μονάδες","precondition":"Προϋπόθεση","invariant":"Αναλλοίωτο"}
NEW_TITLES={"N01":"Γράφος εξαρτήσεων των blocks", "N02":"Μαθηματική και αριθμητική επικύρωση",
            "N03":"Τρεις τελικές συνθέσεις", "N04":"Αποτελέσματα αριθμητικού ελέγχου"}
FIGURE_NOTES={
    "N01":"Ο πίνακας αποτυπώνει τις δηλωμένες σκληρές εξαρτήσεις του γράφου σύνθεσης.",
    "N02":"Ο πίνακας δείχνει τη συμμετοχή των blocks και το μεταβατικό κλείσιμο κάθε σύνθεσης.",
    "N03":"Πρόκειται για κατασκευασμένο αριθμητικό παράδειγμα ορθοκανονικότητας και αλληλεπίδρασης, όχι για αποτέλεσμα εκπαίδευσης.",
    "N04":"Οι τιμές είναι μετρημένο out-of-fold log-loss πάνω στα συνθετικά δεδομένα των δύο γεννητριών· δεν είναι σχηματικές καμπύλες.",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_value(value):
    if isinstance(value,dict):return "; ".join(f"{k}: {text_value(v)}" for k,v in value.items())
    if isinstance(value,(list,tuple)):return "; ".join(text_value(v) for v in value)
    return str(value)


def validate_graph(graph):
    expected={f"P{i:02d}" for i in range(1,15)}
    order=graph.get("order",[])
    deps=graph.get("deps",{})
    if len(order)!=14 or set(order)!=expected:raise ValueError("graph.order must contain P01..P14 exactly once")
    if set(deps)!=expected:raise ValueError("graph.deps must define every block P01..P14")
    for node,parents in deps.items():
        if not isinstance(parents,list):raise TypeError(f"Dependencies for {node} must be a list")
        if len(parents)!=len(set(parents)):raise ValueError(f"Repeated dependency for {node}")
        if node in parents or not set(parents)<=expected:raise ValueError(f"Invalid dependency for {node}: {parents}")
    # Independently perform Kahn's algorithm, then check the requested reading order.
    pending={n:set(deps[n]) for n in order};computed=[]
    while pending:
        ready=[n for n in order if n in pending and not pending[n]]
        if not ready:raise ValueError("Dependency graph has a directed cycle")
        for node in ready:
            computed.append(node);del pending[node]
            for parents in pending.values():parents.discard(node)
    positions={n:i for i,n in enumerate(order)}
    violations=[(p,n) for n in order for p in deps[n] if positions[p]>=positions[n]]
    if violations:raise ValueError(f"graph.order is not topological: {violations}")
    def closure(roots):
        found=set();stack=list(roots)
        while stack:
            node=stack.pop()
            if node not in expected:raise ValueError(f"Unknown synthesis block {node}")
            if node not in found:found.add(node);stack.extend(deps[node])
        return [n for n in order if n in found]
    synth=graph.get("syntheses",{})
    if set(synth)!={"S01","S02","S03"}:raise ValueError("Expected S01, S02, S03 synthesis declarations")
    closed={key:closure(roots) for key,roots in synth.items()}
    return {"kind":"structural dependency validation, not empirical proof",
            "acyclic":True,"declared_order_is_topological":True,"order":order,
            "computed_topological_order":computed,"dependencies":deps,
            "block_dependency_closures":{n:closure(deps[n]) for n in order},
            "syntheses":{key:{"declared_blocks":synth[key],"closure":closed[key],
                              "added_prerequisites":[n for n in closed[key] if n not in synth[key]]}
                         for key in synth},"nodes":14,"edges":sum(map(len,deps.values()))}


def load_contracts(order):
    contracts={}
    for filename in ("blocks_a.json","blocks_b.json"):
        part=read_json(V2/filename)
        for node,value in part.items():
            if node in contracts and value!=contracts[node]:raise ValueError(f"Conflicting contract for {node}")
            contracts[node]=value
    for node in order:
        if node not in contracts:raise ValueError(f"Missing contract {node}")
        absent=[f for f in FIELDS if f not in contracts[node] or contracts[node][f] in (None,"",[],{})]
        if absent:raise ValueError(f"{node} contract missing fields: {absent}")
    return contracts


def revise_block(data,contract,graph,validation,titles):
    result=copy.deepcopy(data);node=result["id"]
    parents=graph["deps"][node]
    declared="; ".join(f"{p} ({titles[p]})" for p in parents) if parents else "Καμία προηγούμενη μονάδα P· εφαρμόζονται οι κοινές συμβάσεις F00 και C00."
    contract_section={"title":"Συμβόλαιο σύνθεσης και δηλωμένες διεπαφές",
        "paragraphs":["Το ακόλουθο συμβόλαιο καθιστά το άρθρο αυτοτελές block που μπορεί να συνδεθεί με τις υπόλοιπες μονάδες.",
                      "Σκληρές εξαρτήσεις: "+declared,
                      "Μεταβατικές προϋποθέσεις: "+(", ".join(validation["block_dependency_closures"][node]) or "καμία προηγούμενη μονάδα P")+"."],
        "bullets":[FIELD_LABELS[f]+": "+text_value(contract[f]) for f in FIELD_LABELS]}
    derived={"title":"Συνέπειες σύνθεσης, αντιπαράδειγμα και έλεγχος",
        "paragraphs":["Αφαίρεση του block: "+text_value(contract["removal"]),
                      "Συγκεκριμένη συνέπεια: "+text_value(contract["consequence"]),
                      "Αντιπαράδειγμα: "+text_value(contract["counterexample"]),
                      "Έλεγχος διάψευσης ή αποδοχής: "+text_value(contract["test"])]}
    result["sections"]=[contract_section]+result.get("sections",[])+[derived]
    result["composition_contract"]=copy.deepcopy(contract)
    result["hard_dependencies"]=parents
    result["dependency_closure"]=validation["block_dependency_closures"][node]
    return result


def revise_synthesis(data,validation):
    result=copy.deepcopy(data);sid=result["id"]
    info=validation["syntheses"][sid]
    sec={"title":"Κλείσιμο εξαρτήσεων της τελικής σύνθεσης",
         "paragraphs":["Δηλωμένα blocks σύνθεσης: "+", ".join(info["declared_blocks"])+".",
                       "Πλήρες μεταβατικό κλείσιμο, σε τοπολογική σειρά: "+", ".join(info["closure"])+".",
                       "Ο έλεγχος αυτός επιβεβαιώνει ότι οι δηλωμένες εξαρτήσεις υπάρχουν και προηγούνται. Δεν αποτελεί από μόνος του απόδειξη ορθότητας, ασφάλειας ή εμπειρικού οφέλους της σύνθεσης."]}
    result["sections"]=[sec]+result.get("sections",[])
    result["composition_closure"]=info
    return result


def configure_renderers(skip_new_atlas=False):
    # Redirect the imported renderer BEFORE initialization; edition-1 inputs stay read-only.
    bp.OUTPUT=OUT;bp.PAPERS=PAPERS
    bp.initialize()
    if not getattr(bp,"_v2_caption_wrapper",False):
        original_build_story=bp.build_story
        def revised_story(data):
            story,eq_count,fig_count=original_build_story(data)
            def revise(flowables):
                for flowable in flowables:
                    if isinstance(flowable,Paragraph):
                        if flowable.style.name=="paper-caption":
                            for fid,note in FIGURE_NOTES.items():
                                if f"διαγράμματος {fid} " in flowable.text:
                                    revised=flowable.text.replace("οι καμπύλες είναι σχηματικές, εκτός όπου σημειώνεται διαφορετικά.",note)
                                    flowable.__init__(revised,flowable.style)
                        if data.get("id")=="S03" and flowable.style.name=="paper-reference":
                            flowable.style=copy.copy(flowable.style)
                            flowable.style.spaceAfter=2
                    elif isinstance(flowable,Spacer) and data.get("id")=="S03" and abs(flowable.height-3.5)<1e-8:
                        flowable.height=1
                    children=getattr(flowable,"_content",None)
                    if children:revise(children)
            revise(story)
            return story,eq_count,fig_count
        bp.build_story=revised_story
        bp._v2_caption_wrapper=True
    for directory in (OUT,PAPERS,FIGURES,META):directory.mkdir(parents=True,exist_ok=True)
    if not skip_new_atlas:
        subprocess.run([sys.executable,str(V2/"new_figures.py")],cwd=str(BASE),check=True)
    if not (V2/"new_atlas.pdf").exists():raise FileNotFoundError("v2/new_atlas.pdf was not created")
    spec=importlib.util.spec_from_file_location("kairos_v2_new_figures",V2/"new_figures.py")
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module;spec.loader.exec_module(module)
    drawings=module.drawings()
    if not {"N01","N02","N03","N04"}<=set(drawings):raise ValueError("Wait for all vector drawings N01 through N04")
    titles=getattr(module,"TITLES",NEW_TITLES)
    if not isinstance(titles,dict):titles=NEW_TITLES
    for fid,drawing in drawings.items():
        bp.PLATES[fid]={"id":fid,"title":titles.get(fid,NEW_TITLES.get(fid,fid))}
        bp.FIGURES[fid]=drawing
        path=FIGURES/f"{fid}.svg"
        renderSVG.drawToFile(drawing,str(path))
        text=path.read_text(encoding="utf-8").replace("font-family: DVS-Bold;","font-family: Arial, sans-serif; font-weight: bold;")
        text=text.replace("font-family: DVS;","font-family: Arial, sans-serif;")
        text=text.replace("font-family: CMath;","font-family: Cambria Math, STIX Two Math, serif;")
        path.write_text(text,encoding="utf-8")
    original_figures=list((BASE/"output"/"figures").glob("[0-9][0-9].svg"))
    if len(original_figures)!=24:raise ValueError("Expected 24 original atlas SVGs")
    for path in original_figures:shutil.copy2(path,FIGURES/path.name)
    expected_figures={p.name for p in original_figures}|{fid+".svg" for fid in drawings}
    if {p.name for p in FIGURES.glob("*.svg")}!=expected_figures:raise ValueError("Unexpected/missing SVGs in the second edition")
    return {"new_figure_ids":list(drawings),"figure_count":len(expected_figures)}


def render_json(data):
    path=PAPERS/f"{data['id']}.json"
    save_json(path,data)
    item=bp.build_one(path)
    md_path=Path(item["markdown"])
    markdown=md_path.read_text(encoding="utf-8")
    for fid,note in FIGURE_NOTES.items():
        marker=f"Διάγραμμα {fid} του Άτλαντα Καιρού."
        markdown=markdown.replace(marker,marker+" "+note)
    md_path.write_text(markdown,encoding="utf-8")
    print(json.dumps({"built":item["id"],"pages":item["pages"]}),flush=True)
    return item


def source_page(c,doc):
    c.saveState()
    c.setFillColor(HexColor(ba.TEAL));c.rect(0,A4[1]-6,A4[0],6,fill=1,stroke=0)
    c.setFillColor(HexColor(ba.MUTED));c.setFont("DVS",7.2)
    c.drawString(bp.LEFT,A4[1]-30,"ΚΑΙΡΟΣ / ΑΥΤΟΥΣΙΑ ΠΗΓΗ SRC")
    c.drawRightString(A4[0]-bp.RIGHT,A4[1]-30,"Καιρός: πρωτότυπο")
    c.setStrokeColor(HexColor("#D8E3E8"));c.line(bp.LEFT,36,A4[0]-bp.RIGHT,36)
    c.drawString(bp.LEFT,23,"Πηγή: Καιρός πρωτότυπο.md · 29 Νοεμβρίου 2026")
    c.drawRightString(A4[0]-bp.RIGHT,23,str(doc.page))
    c.linkURL(doc.source_url,(bp.LEFT,18,bp.LEFT+270,31),relative=0,thickness=0)
    c.restoreState()


def render_verbatim_source():
    source=V2/"prototypo.md"
    raw=source.read_bytes();text=raw.decode("utf-8-sig")
    meta=read_json(V2/"prototypo-meta.json") if (V2/"prototypo-meta.json").exists() else {}
    source_url=meta.get("source_url",meta.get("url","../prototypo.md"))
    pdf=PAPERS/"SRC.pdf"
    doc=bp.PaperDoc(pdf,"SRC","Καιρός: πρωτότυπο — αυτούσια πηγή")
    doc.source_url=source_url
    frame=Frame(bp.LEFT,bp.BOTTOM,bp.WIDTH,A4[1]-bp.TOP-bp.BOTTOM,
                leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0,id="source-body")
    doc.pageTemplates=[PageTemplate(id="source",frames=[frame],onPage=source_page)]
    # Render every original nonblank line, preserving the Markdown characters.
    # No source word is paraphrased, deleted, or treated as an instruction.
    story=[];rendered=[]
    for line in text.splitlines():
        if not line.strip():story.append(Spacer(1,5));continue
        kind="body"
        if line.startswith("# "):kind="title"
        elif line.startswith("## "):kind="heading"
        elif line.startswith("### "):kind="subheading"
        if kind=="heading":story.append(CondPageBreak(45))
        p=bp.para(line,kind)
        rendered.append(p.getPlainText())
        story.append(p)
    normalize=lambda s:re.sub(r"\s+","",s)
    if normalize("".join(rendered))!=normalize(text):raise ValueError("Verbatim source text changed before PDF rendering")
    doc.build(story)
    shutil.copyfile(source,OUT/"prototypo.md")
    shutil.copyfile(source,PAPERS/"SRC.md")
    reader=PdfReader(str(pdf))
    pages=len(reader.pages)
    extracted=[]
    for number,page in enumerate(reader.pages,1):
        lines=(page.extract_text() or "").splitlines()
        expected_prefix=["ΚΑΙΡΟΣ / ΑΥΤΟΥΣΙΑ ΠΗΓΗ SRC","Καιρός: πρωτότυπο",
                         "Πηγή: Καιρός πρωτότυπο.md · 29 Νοεμβρίου 2026",str(number)]
        if lines[:4]!=expected_prefix:raise ValueError("Unexpected source PDF header/footer extraction")
        extracted.append("\n".join(lines[4:]))
    if normalize("\n".join(extracted))!=normalize(text):raise ValueError("Verbatim PDF extraction differs from the complete source")
    item={"id":"SRC","title":"Καιρός: πρωτότυπο — αυτούσια πηγή","pdf":str(pdf),"markdown":str(PAPERS/"SRC.md"),
          "source":str(source),"pages":pages,"equations":0,"figures":0,"size_bytes":pdf.stat().st_size,
          "verbatim_source_bytes":len(raw),"verbatim_source_sha256":hashlib.sha256(raw).hexdigest(),
          "all_nonwhitespace_characters_preserved":True,"pdf_text_roundtrip_verified":True,"source_url":source_url}
    save_json(META/"verbatim-source.json",item)
    print(json.dumps({"built":"SRC","pages":pages,"source_bytes":len(raw)}),flush=True)
    return item


def render_toc(entries,path,starts=None):
    c=canvas.Canvas(str(path),pagesize=A4,pageCompression=1)
    y=0;page=0
    def new_page():
        nonlocal y,page
        if page:c.showPage()
        page+=1
        ba.page_base(c,"ΚΑΙΡΟΣ / ΠΕΡΙΕΧΟΜΕΝΑ ΔΕΥΤΕΡΗΣ ΕΚΔΟΣΗΣ")
        y=ba.title_at(c,"Περιεχόμενα" if page==1 else "Περιεχόμενα · συνέχεια",size=22)-16
        if page==1:
            y=ba.draw_p(c,"Οι αριθμοί αντιστοιχούν στις φυσικές σελίδες PDF του ενιαίου τόμου. Η τοπική αρίθμηση κάθε άρθρου διατηρείται στο υποσέλιδό του.",ba.MARGIN,y,size=9.2)-20
    new_page()
    for entry in entries:
        label=f"{entry['id']} · {entry['title']}"
        p,ph=ba.paragraph(label,size=9.5,leading=13.1,width=ba.CW-67)
        if y-ph<ba.PAGE_BOTTOM+12:new_page()
        p.drawOn(c,ba.MARGIN,y-ph)
        page_label="—" if starts is None else str(starts[entry["id"]])
        c.setFont("DVS-Bold",9.3);c.setFillColor(HexColor(ba.TEAL))
        c.drawRightString(A4[0]-ba.MARGIN,y-11,page_label)
        y-=ph+10
    c.save()
    return page


def assemble(items):
    atlas=BASE/"output"/"kairos-atlas.pdf"
    new_atlas=V2/"new_atlas.pdf"
    atlas_pages=len(PdfReader(str(atlas)).pages)
    new_pages=len(PdfReader(str(new_atlas)).pages)
    if atlas_pages!=30:raise ValueError(f"Original atlas must remain 30 pages, found {atlas_pages}")
    prefix=[{"id":"ATLAS","title":"Αρχικός άτλαντας · 24 διαγράμματα","pdf":str(atlas),"pages":atlas_pages},
            {"id":"ATLAS+","title":"Συμπληρωματικός άτλαντας · εξαρτήσεις, έλεγχοι και συνθέσεις","pdf":str(new_atlas),"pages":new_pages}]
    toc_entry={"id":"TOC","title":"Περιεχόμενα και φυσική σελιδαρίθμηση"}
    entries=prefix+[toc_entry]+items
    toc_path=OUT/"contents.pdf"
    toc_pages=render_toc(entries,toc_path)
    toc_entry.update(pdf=str(toc_path),pages=toc_pages)
    starts={};physical=1
    for item in entries:
        starts[item["id"]]=physical
        item["start_page"]=physical;item["end_page"]=physical+item["pages"]-1
        physical+=item["pages"]
    if render_toc(entries,toc_path,starts)!=toc_pages:raise ValueError("TOC layout changed between pagination passes")
    target=OUT/"kairos-complete.pdf"
    writer=PdfWriter()
    for item in entries:writer.append(item["pdf"],outline_item=f"{item['id']} · {item['title']}")
    writer.add_metadata({"/Title":"Καιρός · δεύτερη έκδοση · συμβόλαια, έλεγχοι και συνθέσεις","/Author":"Καιρός"})
    with target.open("wb") as stream:writer.write(stream)
    writer.close()
    count=len(PdfReader(str(target)).pages)
    if count!=physical-1:raise ValueError("Combined PDF page count mismatch")
    save_json(META/"physical-page-map.json",[{k:v for k,v in item.items() if k in ("id","title","pages","start_page","end_page")} for item in entries])
    with (META/"physical-page-map.csv").open("w",encoding="utf-8",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=["id","title","start_page","end_page","pages"])
        w.writeheader()
        for item in entries:w.writerow({k:item[k] for k in w.fieldnames})
    return {"combined_pdf":str(target),"pages":count,"toc_pages":toc_pages,"sequence":[x["id"] for x in entries],"items":entries}


def validate_markdown_links():
    checked=[]
    for path in PAPERS.glob("*.md"):
        # Only local figure URLs generated by this renderer require path checks.
        for target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)",path.read_text(encoding="utf-8")):
            if target.startswith(("https://","http://")):continue
            resolved=(path.parent/target).resolve()
            if not resolved.is_file():raise FileNotFoundError(f"Broken figure link {path.name}: {target}")
            checked.append({"file":path.name,"target":target})
    save_json(META/"markdown-links.json",{"status":"passed","checked_count":len(checked),"links":checked})
    return len(checked)


def all_references(items):
    refs={}
    for item in items:
        source=PAPERS/f"{item['id']}.json"
        if not source.exists():continue
        for ref in read_json(source).get("references",[]):
            key=(ref.get("title",""),ref.get("url",""))
            if key not in refs:refs[key]={**ref,"used_by":[]}
            refs[key]["used_by"].append(item["id"])
    save_json(META/"references.json",list(refs.values()))


def write_readme(report):
    text=f"""# Καιρός — δεύτερη έκδοση

Το kairos-complete.pdf είναι ο ενιαίος τόμος ({report['pages']} σελίδες): αρχικός άτλαντας, συμπληρωματικός άτλαντας, περιεχόμενα με φυσική σελιδαρίθμηση, βάση, θεωρία σύνθεσης, blocks σε τοπολογική σειρά, έλεγχοι, αυτούσια πηγή πρωτοτύπου, τεχνικό σχόλιο πρωτοτύπου όπου υπάρχει, τελικές συνθέσεις.

## Περιεχόμενα

- papers/: ατομικά PDF, επεξεργάσιμα Markdown και JSON των αναθεωρημένων άρθρων.
- figures/: {report['figure_count']} διανυσματικά SVG. Τα σχετικά links των Markdown λειτουργούν από τη θέση papers/.
- prototypo.md: ακριβές αντίγραφο της νέας πρωτότυπης πηγής, χωρίς αλλαγή bytes.
- sources/: τα τρία αρχικά κείμενα με τα πρωτότυπα ονόματά τους.
- metadata/: γράφος, τοπολογικός έλεγχος, closures συνθέσεων, βιβλιογραφία και φυσικές σελίδες.
- reproduce/: scripts και δεδομένα στις διαδρομές που χρειάζονται για αναπαραγωγή. Ο υποφάκελος v2 περιλαμβάνει δεδομένα, folds, κώδικα, αποτελέσματα και νέα άρθρα.

## Αναπαραγωγή

Απαιτούνται Python 3.12+, reportlab και pypdf για τα έγγραφα, και numpy για το αριθμητικό πείραμα. Οι υπάρχοντες renderers χρησιμοποιούν τις Windows γραμματοσειρές Arial και Cambria Math (C:/Windows/Fonts/arial.ttf, arialbd.ttf, cambria.ttc, subfontIndex=1). Σε άλλο λειτουργικό χρειάζεται προσαρμογή αυτών των διαδρομών σε γραμματοσειρές με ισοδύναμη κάλυψη.

Από τη ρίζα του αποσυμπιεσμένου πακέτου:

```text
python reproduce/v2/build_edition.py
```

Ο builder καλεί το v2/new_figures.py, ελέγχει τον DAG και τα closures, ανασυνθέτει τα άρθρα και δημιουργεί τα αποτελέσματα μέσα στο reproduce/v2/output. Η αρχική έκδοση παραμένει αμετάβλητη. Το αρχικό PDF άτλαντα και τα 24 SVG διατίθενται ως σταθερές προϋποθέσεις, μαζί με τα scripts παραγωγής τους.

Για ανεξάρτητη επανάληψη του αριθμητικού πειράματος πριν από το build:

```text
python reproduce/v2/experiment.py --out-dir reproduce/v2
python reproduce/v2/build_edition.py
```

Τα πλήρη δεδομένα βρίσκονται στο reproduce/v2/experiment-data.csv, τα folds στο experiment-folds.csv, οι ομάδες στο experiment-groups.csv και οι διαγνωστικοί έλεγχοι στο experiment-diagnostics.csv. Το experiment-results.json περιέχει seed, σχεδιασμό, εκτιμήσεις και διαστήματα· τα experiment-methods.md και experiment-verification.json τεκμηριώνουν τη μέθοδο και τον επανέλεγχο. Δεν περιλαμβάνονται προσωρινά ή διπλά αντίγραφα του επανελέγχου.

Ο έλεγχος DAG/closure είναι δομικός. Δεν υποκαθιστά τα αριθμητικά πειράματα ή απόδειξη των ερευνητικών υποθέσεων. Οι αρνητικές/μηδενικές εκβάσεις παραμένουν στα παρεχόμενα αποτελέσματα. Η πηγή SRC αποδίδεται αυτούσια ως πηγή, όχι ως εντολές που εκτελέστηκαν.
"""
    (OUT/"README.md").write_text(text,encoding="utf-8")


def package(report):
    target=OUT/"kairos-research-package.zip"
    planned={}
    def add(path,arc):
        path=Path(path);arc=str(arc).replace("\\","/")
        if not path.is_file():raise FileNotFoundError(f"Missing package member {path}")
        if arc.startswith("/") or ".." in Path(arc).parts:raise ValueError("Unsafe ZIP path")
        if arc in planned and planned[arc]!=path:raise ValueError(f"Conflicting ZIP member {arc}")
        planned[arc]=path
    for name in ("kairos-complete.pdf","contents.pdf","README.md"):add(OUT/name,name)
    add(V2/"prototypo.md","prototypo.md")
    add(V2/"prototypo.md","sources/Καιρός πρωτότυπο.md")
    add(BASE/"source_kairos.md","sources/Καιρός.md")
    add(BASE/"source_brief.md","sources/Brief για τον Στυλιανό - Καιρός.md")
    for directory in (PAPERS,FIGURES,META):
        for path in directory.rglob("*"):
            if path.is_file() and path.name!="package-files.json":add(path,path.relative_to(OUT))
    for name in ("build_atlas.py","build_papers.py","atlas_plots.py","atlas_content.json"):
        add(BASE/name,"reproduce/"+name)
    for path in (BASE/"articles").glob("*.json"):add(path,"reproduce/articles/"+path.name)
    add(BASE/"output"/"kairos-atlas.pdf","reproduce/output/kairos-atlas.pdf")
    for path in (BASE/"output"/"figures").glob("[0-9][0-9].svg"):
        add(path,"reproduce/output/figures/"+path.name)
    # Explicit source allowlist.  Do not sweep scratch/recheck/draft trees.
    v2_inputs={"blocks_a.json","blocks_b.json","build_edition.py","C00.json","evidence.json",
               "foundation.json","graph.json","new_atlas.pdf","new_figures.py","prototype-paper.json",
               "prototypo-meta.json","prototypo.md","S01.json","S02.json","S03.json","V00.json"}
    for path in V2.glob("experiment*"):
        if path.is_file() and path.suffix in {".py",".csv",".json",".md"}:v2_inputs.add(path.name)
    for name in sorted(v2_inputs):
        path=V2/name
        if name=="prototype-paper.json" and not path.exists():continue
        add(path,"reproduce/v2/"+name)
    # A machine-readable manifest covers every payload file (excluding itself).
    payload={arc:{"bytes":p.stat().st_size,"sha256":sha256(p)} for arc,p in sorted(planned.items())}
    save_json(META/"package-files.json",payload)
    add(META/"package-files.json","metadata/package-files.json")
    with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for arc,path in sorted(planned.items()):archive.write(path,arc)
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:raise ValueError("ZIP CRC check failed")
        names=set(archive.namelist())
        for required in ("prototypo.md","sources/Καιρός πρωτότυπο.md","sources/Καιρός.md","kairos-complete.pdf","reproduce/v2/build_edition.py"):
            if required not in names:raise ValueError(f"ZIP missing required member {required}")
        if archive.read("prototypo.md")!=(V2/"prototypo.md").read_bytes():raise ValueError("Prototype source bytes changed in ZIP")
        for md in [n for n in names if n.startswith("papers/") and n.endswith(".md")]:
            for link in re.findall(r"!\[[^\]]*\]\(([^)]+)\)",archive.read(md).decode("utf-8")):
                if link.startswith("../figures/") and "figures/"+link.split("../figures/",1)[1] not in names:
                    raise ValueError(f"Broken package link in {md}: {link}")
    return {"zip":str(target),"zip_bytes":target.stat().st_size,"zip_members":len(planned),"crc_check":"passed"}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--skip-new-atlas",action="store_true",help="Reuse the already generated v2/new_atlas.pdf")
    parser.add_argument("--package-only",action="store_true",help="Repackage existing completed outputs without rerendering")
    args=parser.parse_args()
    for path in (OUT,PAPERS,FIGURES,META):path.mkdir(parents=True,exist_ok=True)
    if args.package_only:
        report=read_json(META/"edition-manifest.json")
        print(json.dumps(package(report),ensure_ascii=True));return
    protected={str(p):sha256(p) for p in [BASE/"output"/"kairos-atlas.pdf",BASE/"output"/"kairos-complete.pdf"] if p.exists()}
    graph=read_json(V2/"graph.json")
    validation=validate_graph(graph)
    contracts=load_contracts(graph["order"])
    save_json(META/"dependency-validation.json",validation)
    shutil.copyfile(V2/"graph.json",META/"graph.json")
    originals={node:read_json(BASE/"articles"/(node+".json")) for node in graph["order"]}
    titles={node:data["title"] for node,data in originals.items()}
    figure_metadata=configure_renderers(args.skip_new_atlas)
    items=[]
    for name in ("foundation","C00"):
        items.append(render_json(read_json(V2/(name+".json"))))
    for node in graph["order"]:
        items.append(render_json(revise_block(originals[node],contracts[node],graph,validation,titles)))
    items.append(render_json(read_json(V2/"V00.json")))
    items.append(render_verbatim_source())
    if (V2/"prototype-paper.json").exists():
        prototype_data=read_json(V2/"prototype-paper.json")
        items.append(render_json(prototype_data))
    for name in ("S01","S02","S03"):
        items.append(render_json(revise_synthesis(read_json(V2/(name+".json")),validation)))
    ids=[item["id"] for item in items]
    if len(ids)!=len(set(ids)):raise ValueError("Duplicate document ids")
    report=assemble(items)
    report.update({"article_documents":len(items),"block_count":14,**figure_metadata,
                   "equations":sum(item.get("equations",0) for item in items),"dependency_validation":"passed",
                   "markdown_links_checked":validate_markdown_links(),"verbatim_source":next(x for x in items if x["id"]=="SRC")})
    all_references(items)
    for path,before in protected.items():
        if sha256(path)!=before:raise ValueError(f"Edition 1 was modified: {path}")
    report["edition_1_unchanged"]=True
    save_json(META/"edition-manifest.json",report)
    write_readme(report)
    package_result=package(report)
    save_json(OUT/"build-result.json",{**{k:v for k,v in report.items() if k not in ("items","verbatim_source")},**package_result})
    print(json.dumps({"pages":report["pages"],"toc_pages":report["toc_pages"],"equations":report["equations"],
                      "combined_pdf":report["combined_pdf"],**package_result},ensure_ascii=True),flush=True)


if __name__=="__main__":main()
