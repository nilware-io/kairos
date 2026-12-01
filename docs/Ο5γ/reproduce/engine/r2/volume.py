"""Build the r2 volume and matching, globally numbered PDF extracts from r1."""
import argparse
import copy
import io
import json
import sys
import zipfile
from pathlib import Path

R2 = Path(__file__).resolve().parent
BASE = R2.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(R2))
from pypdf import PdfReader, PdfWriter
from pypdf.annotations import Link
from pypdf.constants import PageLabelStyle
from pypdf.generic import ArrayObject, DictionaryObject, NameObject, NumberObject, TextStringObject
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.platypus import CondPageBreak, Paragraph, Spacer

import build_atlas as ba
import build_papers as bp
from v2.build_edition import FIGURE_NOTES

WORK = R2 / "work"
RAW = WORK / "papers"
OUT = R2 / "output"
PARTS = OUT / "parts"
R1 = BASE / "v2/output"
W, H = A4
ORDER = [d for d in json.loads((R1/'metadata/edition-manifest.json').read_text(encoding='utf8'))['sequence']
         if d not in ('ATLAS','ATLAS+','TOC')]
PLATE_IDS = [f"{i:02d}" for i in range(1,25)] + [f"N0{i}" for i in range(1,5)]
SOURCE_TITLE = "Καιρός: πρωτότυπο — αυτούσια πηγή"
CHANGE_TITLE = "Αλλαγές r1 → r2"

def load(path):
    return json.loads(path.read_text(encoding='utf8'))

def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf8')

def frame(c, head, foot, right=''):
    c.saveState()
    c.setFillColor(HexColor(ba.TEAL))
    c.rect(0,H-6,W,6,stroke=0,fill=1)
    c.setFillColor(HexColor(ba.MUTED)); c.setFont('DVS',7.3)
    c.drawString(50,H-30,head)
    c.drawRightString(W-50,H-30,bp.short_header(right))
    c.setStrokeColor(HexColor('#D8E3E8')); c.setLineWidth(.6)
    c.line(50,36,W-50,36)
    c.drawString(50,23,foot)
    c.restoreState()

def paper_frame(c, doc):
    if doc.paper_id == 'SRC':
        frame(c,"ΚΑΙΡΟΣ / ΑΥΤΟΥΣΙΑ ΠΗΓΗ SRC","[S2] Καιρός πρωτότυπο r2.md, 29/11/2026","Καιρός: πρωτότυπο")
    else:
        frame(c,f"ΚΑΙΡΟΣ / {doc.paper_id}",f"Καιρός r2 · {doc.paper_id}",doc.paper_title)

def source_paper():
    raw=(WORK/'source-prototype-r2.md').read_bytes()
    assert raw==(BASE/'v2/prototypo.md').read_bytes()
    src=raw.decode('utf8')
    assert 'chatgpt.com/library' not in src
    story=[]
    for line in src.splitlines():
        if not line.strip():
            story.append(Spacer(1,5));continue
        kind='title' if line.startswith('# ') else 'heading' if line.startswith('## ') else 'subheading' if line.startswith('### ') else 'body'
        if kind=='heading':story.append(CondPageBreak(45))
        story.append(bp.para(line,kind))
    bp.PaperDoc(RAW/'SRC.pdf','SRC',SOURCE_TITLE).build(story)

def render_papers():
    import atlas_r2 as atlas
    import editorial
    import math_r2
    import inline_r2
    from p05_addition import apply as excitation
    bp.header_footer=paper_frame
    drawings=atlas.drawings()
    bp.FIGURES=drawings
    bp.PLATES={i:{'title':atlas.figure_title(i)} for i in PLATE_IDS}
    bp.equation_flowables=math_r2.equation_flowables
    inline_r2.install(bp)
    for pid in ORDER:
        if pid=='SRC':
            with inline_r2.verbatim():
                source_paper()
            continue
        data=load(R1/f'papers/{pid}.json')
        if pid=='P05':excitation(data)
        data=editorial.clean_paper(data)
        save_json(RAW/f'{pid}.json',data)
        story, eqs, figs=bp.build_story(data)
        # Preserve the measured N04 caption and other r1 figure-specific captions.
        def adjust(flowables):
            for f in flowables:
                if isinstance(f,Paragraph) and f.style.name=='paper-caption':
                    for fid,note in FIGURE_NOTES.items():
                        if f'διαγράμματος {fid} ' in f.text:
                            f.__init__(f.text.replace('οι καμπύλες είναι σχηματικές, εκτός όπου σημειώνεται διαφορετικά.',note),f.style)
                if pid=='S03' and isinstance(f,Paragraph) and f.style.name=='paper-reference':
                    f.style=copy.copy(f.style); f.style.spaceAfter=2
                if getattr(f,'_content',None):adjust(f._content)
        adjust(story)
        bp.PaperDoc(RAW/f'{pid}.pdf',pid,data['title']).build(story)
        print(f'{pid} · {eqs} equations, {figs} figures',flush=True)

def line(c,text,x,top,width,size,leading=None,bold=False,color=None):
    para,height=ba.paragraph(text,width=width,size=size,leading=leading or size*1.35,bold=bold,color=color or ba.INK)
    para.drawOn(c,x,top-height)
    return height

def changes():
    path=RAW/'CHANGES.pdf'
    c=canvas.Canvas(str(path),pagesize=A4)
    frame(c,'ΚΑΙΡΟΣ / ΣΗΜΕΙΩΜΑ ΕΚΔΟΣΗΣ','Καιρός r2 · 30 Νοεμβρίου 2026')
    y=H-63
    y-=line(c,CHANGE_TITLE,50,y,W-100,23,bold=True)+30
    rows=[
        ('Πηγές','Οι εσωτερικές παραπομπές αναγράφουν το όνομα και την ημερομηνία του αρχείου. Η σελίδα πηγών του άτλαντα περιλαμβάνει πλέον το Attention Is All You Need των Vaswani et al. (2017), με κωδικό [T].'),
        ('Εξισώσεις','Οι εξισώσεις των διαγραμμάτων και των άρθρων στοιχειοθετήθηκαν από LaTeX. Οι δείκτες, οι εκθέτες και τα όρια των ολοκληρωμάτων έχουν χωριστές θέσεις. Διατηρήθηκαν οι αριθμοί του r1.'),
        ('Ορολογία','Ενοποιήθηκαν οι ελληνικοί όροι και η πρώτη αγγλική απόδοσή τους. Οι μονάδες χαρακτηρίζονται ανάλογα με το περιεχόμενό τους. Η αυτούσια πηγή διατηρεί το δικό της λεξιλόγιο.'),
        ('Κείμενο και διαγράμματα','Διορθώθηκαν η διατύπωση για τα σύμβολα του λεξιλογίου και οι αναφορές του συντάκτη σε πρώτο ενικό. Στο 01 διακρίνεται η σύνδεση από τις σημασιολογικές μονάδες στην πρόβλεψη. Στο N04 ο οριζόντιος άξονας έχει ομοιόμορφες υποδιαιρέσεις και η σελίδα ένα υποσέλιδο.'),
        ('Ρυθμός διέγερσης','Το P05 και το διάγραμμα 07 ενσωματώνουν την πρόταση της 29/11 για χρονισμό από συμβάντα εισόδου-εξόδου και από το πραγματικό ρολόι των πράξεων. Η νέα εξίσωση P05.10 δίνει μία δυνατή τυποποίηση. Οι αριθμητικές τιμές του συνθετικού πειράματος προέρχονται από την εκτέλεση του r1.'),
        ('Περιεχόμενα και σελιδοποίηση','Τα Περιεχόμενα και ο χάρτης των διαγραμμάτων ακολουθούν τη σελίδα τίτλου. Οι αριθμοί στα υποσέλιδα, στον τόμο και στα επιμέρους PDF παραπέμπουν στις ίδιες σελίδες.')
    ]
    for a,b in rows:
        y-=line(c,a,50,y,W-100,12,bold=True,color=ba.TEAL)+4
        y-=line(c,b,50,y,W-100,10.25)+16
    assert y>42,y
    c.save()

def contents(paper_items,figures,atlas_end):
    path=WORK/'contents.pdf'
    c=canvas.Canvas(str(path),pagesize=A4)
    rects=[]
    def column(entries,x,y,width,size,step):
        for code,title,number in entries:
            rowtop=y
            code_w=48
            c.setFillColor(HexColor(ba.TEAL));c.setFont('DVS-Bold',size-.25)
            c.drawString(x,y-size,code)
            ht=line(c,title,x+code_w,y,width-code_w-33,size,leading=size*1.24)
            c.drawRightString(x+width,y-size,str(number))
            y-=max(ht,11)+step
            rects.append((c.getPageNumber(),(x,rowtop-max(ht,11)-2,x+width,rowtop+2),number))
        if y<40:raise ValueError(f'Contents overflow: {y}')
        return y
    frame(c,'ΚΑΙΡΟΣ / ΠΕΡΙΕΧΟΜΕΝΑ','Καιρός r2 · Περιεχόμενα')
    y=H-57-line(c,'Περιεχόμενα',50,H-57,W-100,22,bold=True)-7
    y-=line(c,'Οι αριθμοί παραπέμπουν στις σελίδες του τόμου και στα αντίστοιχα υποσέλιδα των επιμέρους PDF.',50,y,W-100,9.3)+14
    column([('','Άτλαντας διαγραμμάτων και εξισώσεων',1),('','Χάρτης των 28 διαγραμμάτων',3)]
           + [(p['id'] if p['id']!='CHANGES' else '',p['title'],p['start_page']) for p in paper_items],50,y,W-100,10.0,9.0)
    c.showPage()
    frame(c,'ΚΑΙΡΟΣ / ΠΕΡΙΕΧΟΜΕΝΑ','Καιρός r2 · Χάρτης του άτλαντα')
    y=H-57-line(c,'Χάρτης του άτλαντα',50,H-57,W-100,22,bold=True)-10
    y-=line(c,'Κάθε αριθμός δεξιά οδηγεί στην πλήρη σελίδα του αντίστοιχου διαγράμματος.',50,y,W-100,9.3)+20
    column([(i,t,n) for i,t,n in figures],50,y,W-100,10.0,8.6)
    c.save()
    return path,rects

def folios(count):
    buf=io.BytesIO()
    c=canvas.Canvas(buf,pagesize=A4)
    for p in range(1,count+1):
        c.setFillColor(HexColor(ba.MUTED));c.setFont('DVS',8)
        c.drawRightString(W-50,23,str(p))
        c.showPage()
    c.save();buf.seek(0)
    return PdfReader(buf)

def write_pdf(writer,path,title):
    writer.add_metadata({'/Title':title,'/Author':'Καιρός','/Subject':'Έκδοση r2 · 30/11/2026'})
    with path.open('wb') as f:writer.write(f)

def assemble():
    from atlas_r2 import figure_title
    atlas=PdfReader(WORK/'atlas.pdf')
    atlas_manifest=load(WORK/'atlas-manifest.json')
    assert len(atlas.pages)==atlas_manifest['raw_pages']
    map_pages={n-1 for n in atlas_manifest['map_pages']}
    plate_at={d['id']:d['raw_page']-1 for d in atlas_manifest['figures']}
    assert sorted(plate_at)==sorted(PLATE_IDS) and map_pages
    # One old diagram-map page moves to TOC page 3; one global TOC page is added.
    idx=[i for i in range(1,len(atlas.pages)) if i not in map_pages]
    global_at={raw:i+4 for i,raw in enumerate(idx)}
    atlas_end=3+len(idx)
    items=[]; nxt=atlas_end+1
    for pid in ORDER+['CHANGES']:
        file=RAW/f'{pid}.pdf'
        n=len(PdfReader(file).pages)
        title=SOURCE_TITLE if pid=='SRC' else CHANGE_TITLE if pid=='CHANGES' else load(RAW/f'{pid}.json')['title']
        items.append(dict(id=pid,title=title,start_page=nxt,end_page=nxt+n-1,pages=n));nxt+=n
    figures=[(fid,figure_title(fid),global_at[pos]) for fid,pos in plate_at.items()]
    toc,links=contents(items,figures,atlas_end)
    writer=PdfWriter()
    writer.append(atlas,pages=[0],import_outline=False)
    writer.append(toc,import_outline=False)
    writer.append(atlas,pages=idx,import_outline=False)
    for d in items:
        writer.append(RAW/(d['id']+'.pdf'),outline_item=d['id']+' · '+d['title'])
    total=len(writer.pages)
    assert total==nxt-1
    stamp=folios(total)
    for i,page in enumerate(writer.pages):
        page.merge_page(stamp.pages[i])
    writer.set_page_label(0,total-1,style=PageLabelStyle.DECIMAL,start=1)
    # Explicit destinations make the TOC useful in readers without text search.
    first=writer.get_outline_root().get('/First')
    writer.add_outline_item('Καιρός r2',0,before=first)
    writer.add_outline_item('Περιεχόμενα',1,before=first)
    parent=writer.add_outline_item('Χάρτης του άτλαντα',2,before=first,is_open=False)
    for key,title,n in figures:writer.add_outline_item(f'{key} · {title}',n-1,parent=parent)
    for pn,rect,target in links:
        writer.add_annotation(pn,Link(rect=rect,target_page_index=target-1,border=[0,0,0]))
    final=OUT/'Kairos-r2.pdf'
    write_pdf(writer,final,'Καιρός r2')
    master=PdfReader(final)
    all_items=[dict(id='ATLAS',title='Καιρός r2 · Άτλαντας',start_page=1,end_page=atlas_end,pages=atlas_end)]+items
    for d in all_items:
        w=PdfWriter()
        a,b=d['start_page'],d['end_page']
        w.append(master,pages=(a-1,b),import_outline=True)
        if d['id']=='ATLAS':
            # Links on the index of the extracted atlas open its sibling papers.
            for ix in (1,2):
                w.pages[ix].pop('/Annots',None)
            for pn,rect,target in links:
                if target<=atlas_end:
                    annotation=Link(rect=rect,target_page_index=target-1,border=[0,0,0])
                else:
                    part=next(i for i in items if i['start_page']<=target<=i['end_page'])
                    file_name=part['id']+'.pdf'
                    annotation=Link(rect=rect,url=file_name,border=[0,0,0])
                    annotation[NameObject('/A')]=DictionaryObject({
                        NameObject('/S'):NameObject('/GoToR'),NameObject('/F'):TextStringObject(file_name),
                        NameObject('/D'):ArrayObject([NumberObject(target-part['start_page']),NameObject('/Fit')])
                    })
                w.add_annotation(pn,annotation)
        w.set_page_label(0,b-a,style=PageLabelStyle.DECIMAL,start=a)
        write_pdf(w,PARTS/(d['id']+'.pdf'),'Καιρός r2 · '+d['title'])
    manifest=dict(pages=total,toc_start=2,toc_pages=2,items=all_items,
                  figures=[dict(id=i,title=t,start_page=p) for i,t,p in figures])
    save_json(WORK/'manifest.json',manifest)
    with zipfile.ZipFile(OUT/'Kairos-r2-PDFs.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for d in all_items:
            p=PARTS/(d['id']+'.pdf')
            z.write(p,p.name)
    print(f'{total} pages · {len(all_items)} parts',flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--assemble-only',action='store_true')
    args=parser.parse_args()
    for p in [WORK,RAW,OUT,PARTS]:p.mkdir(parents=True,exist_ok=True)
    ba.initialize()
    if not args.assemble_only:
        render_papers();changes()
    assemble()

if __name__=='__main__':main()
