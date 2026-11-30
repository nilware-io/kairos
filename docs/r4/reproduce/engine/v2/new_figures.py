"""Vector diagrams for the revised Kairos papers."""
from pathlib import Path
import json
import sys

from reportlab.lib.colors import HexColor
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Circle
from reportlab.graphics import renderPDF, renderSVG
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import build_atlas as atlas

INK = "#173E49"
TEAL = "#087F8C"
SAND = "#F7F5ED"
BG = "#FFFFFF"
MUTED = "#536B79"
LABELS = {"P01":"Μονάδες και χρόνος","P02":"Κωδικοποίηση θέσης","P03":"Συντονισμός","P04":"Θυρίδες μνήμης","P05":"Κτύπος και πόροι","P06":"Ενσωμάτωση","P07":"Προεπισκόπηση","P08":"Επιλογή βάθους","P09":"Δικαιώματα","P10":"Έναρξη εκροής","P11":"Χωρητικότητα","P12":"Σχεδιασμός πόρων","P13":"Αισθητήρες","P14":"Δυναμικός πυρήνας"}
TITLES = {"N01":"Ποιες μονάδες χρειάζεται κάθε άρθρο","N02":"Τρεις κατασκευές από κοινές μονάδες","N03":"Οι τέσσερις αντιθέσεις ενός πειράματος 2 × 2","N04":"Μετρημένη log-loss στη συνθετική επικύρωση"}
RESULT_MODELS = ("S", "S_W", "S_P", "S_W_P")
NULL_COLOR = "#AE593A"

def validation_data():
    data=json.loads((HERE/"experiment-results.json").read_text(encoding="utf-8"))
    if data["status"] != "completed_synthetic_validation_only":
        raise ValueError("N04 requires completed synthetic validation results")
    return data

def figure_metadata():
    data=validation_data()
    result={fid:{"id":fid,"title":title,"kind":"conceptual_diagram"} for fid,title in TITLES.items()}
    result["N03"]["kind"]="constructed_exact_example"
    result["N04"].update({
        "kind":"results_figure",
        "source":"experiment-results.json",
        "metric":"aggregate out-of-fold binary log loss in nats per decision; lower is better",
        "groups":data["design"]["groups"],
        "folds":data["design"]["folds"],
        "decisions":data["design"]["total_decisions"],
        "series":{condition:{model:data["aggregate_oof_metrics"][condition][model]["log_loss"] for model in RESULT_MODELS} for condition in ("main","timing_null")},
        "scope":"Measured results of a synthetic logistic feature-recovery validation; not a Transformer or prototype-stage experiment.",
        "comparison":"Same feature sets and group split, separately generated main and timing-null targets; connecting marks do not denote a causal effect or confidence interval.",
    })
    return result

def label(d,x,y,s,size=12,anchor="start",color=INK,bold=False):
    d.add(String(x,y,s,fontName=atlas.text_font(s,bold),fontSize=size,textAnchor=anchor,fillColor=HexColor(color)))

def box(d,x,y,w,h,fill):
    d.add(Rect(x,y,w,h,fillColor=HexColor(fill),strokeColor=HexColor("#D7E4E4"),strokeWidth=.6))

def drawings():
    if "DVS" not in atlas.pdfmetrics.getRegisteredFontNames():
        atlas.initialize()
    graph=json.loads((HERE/"graph.json").read_text(encoding="utf-8"))
    order=graph["order"]
    result={}
    d=Drawing(720,433)
    updated={"P02","P03","P05","P06","P08","P09","P11","P12","P13","P14"}
    label(d,10,411,"Μήτρα εξαρτήσεων · γραμμές άρθρων, στήλες άμεσων προαπαιτουμένων",15,bold=True)
    for j,k in enumerate(order):
        label(d,218+j*35,383,k,11,"middle",MUTED,True)
    for i,k in enumerate(order):
        y=365-i*23
        label(d,10,y-3,k+"   "+LABELS[k],12,color=TEAL if k in updated else INK,bold=k in updated)
        for j,parent in enumerate(order):
            active=parent in graph["deps"][k]
            box(d,202+j*35,y-7,32,16,TEAL if active else ("#E5EFED" if j==i else "#F6F9F8"))
            if active:
                label(d,218+j*35,y-3,"1",11,"middle",BG,True)
    label(d,10,42,"1 = άμεση εξάρτηση. Με πράσινα έντονα γράμματα δηλώνονται οι μονάδες με προσθήκες r4.",11)
    label(d,10,25,"Προθεσμίες και ουρές: P05, P08, P12. Φασματικές μήτρες βαρών: P06, P08, P11, P13.",11)
    label(d,10,8,"Η κοινή βάση F00 προηγείται. Οι έμμεσες εξαρτήσεις προκύπτουν αναδρομικά.",11)
    result["N01"]=d
    def closure(codes):
        seen=set()
        def visit(k):
            if k not in seen:
                seen.add(k)
                for x in graph["deps"][k]:visit(x)
        for x in codes:visit(x)
        return seen
    d=Drawing(720,232)
    label(d,10,212,"Σύνθεση",13,bold=True)
    for j,k in enumerate(order): label(d,168+39*j,212,k,11,"middle",MUTED,True)
    for i,(k,name) in enumerate([("S01","Α · Ελάχιστη"),("S02","Β · Προσαρμοστική"),("S03","Γ · Ταλαντωτές")]):
        y=165-i*46; label(d,10,y+3,name,13,bold=True)
        deps=closure(graph["syntheses"][k])
        for j,id_ in enumerate(order):
            on=id_ in deps
            box(d,150+j*39,y-5,36,23,TEAL if on else SAND)
            if on: label(d,168+j*39,y,"1",13,"middle",BG,True)
    label(d,10,23,"Κάθε στήλη αναφέρεται στο ίδιο συμβόλαιο. Η Γ αλλάζει τον πυρήνα και προσαρμόζει τις κεφαλές ανάγνωσης.",11)
    result["N02"]=d
    d=Drawing(720,228)
    for j,t in enumerate(["Ενεργοποίηση","Σταθερά","Χρόνος a","Φάση b","Συνδυασμός ab","f(a,b)"]):
        label(d,62+j*116,199,t,12,"middle",INK,True)
    for i,(a,b) in enumerate([(-1,-1),(1,-1),(-1,1),(1,1)]):
        y=158-i*31
        for j,val in enumerate([f"({a:+d}, {b:+d})",1,a,b,a*b,4+2*a-b+3*a*b]):
            box(d,8+j*116,y-8,108,25,"#E5F2EF" if j in [0,5] else "#F3F6FA")
            label(d,62+j*116,y,str(val).replace("-","−"),13,"middle")
    label(d,10,23,"Ακριβές αριθμητικό παράδειγμα. Με ίσα βάρη στις τέσσερις συνθήκες, οι τέσσερις στήλες αντιθέσεων είναι ορθοκανονικές.",10.6)
    result["N03"]=d
    data=validation_data()
    design=data["design"]
    metrics=data["aggregate_oof_metrics"]
    d=Drawing(720,385)
    label(d,10,365,"ΑΠΟΤΕΛΕΣΜΑΤΑ · συνθετική επικύρωση",15,bold=True)
    decisions=f'{design["total_decisions"]:,}'.replace(",",".")
    label(d,10,343,f'{design["groups"]} ανεξάρτητες ομάδες · {design["folds"]} πτυχές ελέγχου · {decisions} αποφάσεις OOF',12)
    d.add(Circle(15,321,4,fillColor=HexColor(TEAL),strokeColor=HexColor(TEAL)))
    label(d,26,317,"Κύρια: πληροφοριακός χρόνος / φάση",11.5)
    d.add(Rect(394,317,8,8,fillColor=HexColor(NULL_COLOR),strokeColor=HexColor(NULL_COLOR)))
    label(d,411,317,"Χρονικά ουδέτερος στόχος",11.5)
    label(d,10,291,"Χαρακτηριστικά",11,bold=True)
    label(d,609,291,"Κύρια",11,"end",TEAL,True)
    label(d,704,291,"Ουδέτερη",11,"end",NULL_COLOR,True)
    left,right,low,high=120,531,.52,.70
    def xpos(value):return left+(value-low)/(high-low)*(right-left)
    for tick in (.52,.56,.60,.64,.68,.70):
        tx=xpos(tick)
        d.add(Line(tx,78,tx,278,strokeColor=HexColor("#E3E9E9"),strokeWidth=.7))
        label(d,tx,60,f"{tick:.2f}",10.5,"middle",MUTED)
    d.add(Line(left,78,right,78,strokeColor=HexColor(MUTED),strokeWidth=.8))
    for i,model in enumerate(RESULT_MODELS):
        y=260-i*47
        label(d,10,y-4,model,13,bold=True)
        main=metrics["main"][model]["log_loss"]
        null=metrics["timing_null"][model]["log_loss"]
        d.add(Line(xpos(main),y+4,xpos(null),y-4,strokeColor=HexColor("#A9BABD"),strokeWidth=1.6))
        d.add(Circle(xpos(main),y+4,4.5,fillColor=HexColor(TEAL),strokeColor=HexColor(TEAL)))
        d.add(Rect(xpos(null)-4,y-8,8,8,fillColor=HexColor(NULL_COLOR),strokeColor=HexColor(NULL_COLOR)))
        label(d,609,y-4,f"{main:.4f}",13,"end",TEAL,True)
        label(d,704,y-4,f"{null:.4f}",13,"end",NULL_COLOR,True)
    label(d,326,35,"Log-loss (nats / απόφαση) · μικρότερο = καλύτερο",12,"middle",INK,True)
    label(d,10,12,"S: θέση · W: παρατηρημένο διάστημα + χρόνος · P: φάση γνωστού ταλαντωτή",10.5)
    result["N04"]=d
    return result

def main():
    atlas.initialize()
    pdf=canvas.Canvas(str(HERE/"new_atlas.pdf"),pagesize=A4)
    figs=HERE/"output"/"figures"; figs.mkdir(parents=True,exist_ok=True)
    explanations={
      "N01":["Η μήτρα περιγράφει την επιλεγμένη υλοποίηση του τόμου. Για παράδειγμα, το P08 συνδυάζει την εκτίμηση κινδύνου από το P07 με την εκτέλεση και το κόστος του P05. Αφαίρεση του P07 σημαίνει ότι χρειάζεται άλλος εκτιμητής κινδύνου ή ότι η βαθιά διαδρομή παραμένει πάντα ενεργή.","Η σειρά του πρωτοτύπου 0–6 είναι πειραματική. Οι προαπαιτήσεις εδώ είναι συμβόλαια λογισμικού. Στο πρωτότυπο ένα ιδιωτικό αντίγραφο μπορεί να υλοποιεί το P09 ως σταθερή πολιτική μίας συνόδου.","Στο r4 οι προθεσμίες και ο έλεγχος εισόδου αναπτύσσονται στα P05, P08 και P12. Οι φασματικές μήτρες βαρών συνδέουν τα P06, P08, P11 και P13 με το N08. Τα T00 και V00 περιγράφουν τον έλεγχο με μαντείο. Οι δύο θεματικές διατρέχουν τις υπάρχουσες δομικές μονάδες."],
      "N02":["Η Α δίνει μετρήσιμη αφετηρία. Η Β προσθέτει πόρους, επανάληψη, συντονισμό και αισθητήρες. Η Γ κρατά χρονικά γεγονότα και δικαιώματα, αλλά εξελίσσει μιγαδικές καταστάσεις και επανεκπαιδεύει την ανάγνωση.","Ο πίνακας δείχνει συμμετοχή και όλους τους προαπαιτούμενους κόμβους. Η σειρά ανάγνωσης δεν καθορίζει τη χρονική σειρά όλων των γεγονότων. Η ανάδραση υλοποιείται με την κατάσταση του επόμενου κτύπου."],
      "N03":["Το f είναι κατασκευασμένο παράδειγμα του C00. Οι συντελεστές είναι οι μέσοι όροι του f επί κάθε στήλη αντίθεσης: 4, 2, −1 και 3. Το τελευταίο 3 δηλώνει αλληλεπίδραση, ακόμη και όταν ο πίνακας σχεδιασμού είναι ακριβώς ορθοκανονικός.","Ο έλεγχος στις έννοιες ball, door, owl, share και rain του πρωτοτύπου χρησιμοποιεί διαφορετικό πίνακα, με στήλες τα διανύσματα εννοιών. Ένας τρίτος έλεγχος αφορά τις μεταβολές προβλέψεων όταν ενεργοποιείται κάθε μηχανισμός."],
      "N04":["Το σχήμα αποτυπώνει αριθμητικά αποτελέσματα από το experiment-results.json. Κάθε ομάδα είναι μία συνθετική σύνοδος με μοναδικό ομιλητή και ιστορία: 100 ομάδες, 128 αποφάσεις ανά ομάδα και πέντε πτυχές, με 20 ομάδες ελέγχου ανά πτυχή. Κάθε πρόβλεψη προέρχεται από μοντέλο που δεν εκπαιδεύτηκε στην αντίστοιχη ομάδα. Οι τιμές είναι συγκεντρωτική OOF log-loss, με στρογγυλοποίηση τεσσάρων δεκαδικών.","Στην κύρια συνθήκη ο παρατηρημένος χρόνος και η γνωστή φάση συμμετέχουν στη δημιουργία του στόχου. Στη χρονικά ουδέτερη συνθήκη αφαιρούνται από αυτόν. Πρόκειται για δύο γεννήτριες στόχων με κοινό διαχωρισμό ομάδων· οι γραμμές συνδέουν τις δύο τιμές κάθε συνόλου χαρακτηριστικών, δεν είναι διαστήματα εμπιστοσύνης ή εκτιμήσεις αιτιακής επίδρασης.","Η εκτέλεση χρησιμοποιεί λογιστική παλινδρόμηση σε συνθετικά χαρακτηριστικά. Ελέγχει την ανάκτηση διαθέσιμου σήματος, όχι υπεροχή Transformer, φυσικό συντονισμό ή ολοκλήρωση των σταδίων 0–6 του πρωτοτύπου. Τα πλήρη αποτελέσματα και οι πρόσθετοι έλεγχοι παρουσιάζονται στο V00."] }
    for fid,d in drawings().items():
        svg=figs/(fid+".svg")
        renderSVG.drawToFile(d,str(svg))
        svg.write_text(svg.read_text(encoding="utf-8").replace("DVS-Bold","Arial").replace("DVS","Arial"),encoding="utf-8")
        atlas.page_base(pdf,"ΚΑΙΡΟΣ / ΑΠΟΤΕΛΕΣΜΑΤΑ ΣΥΝΘΕΤΙΚΗΣ ΕΠΙΚΥΡΩΣΗΣ" if fid=="N04" else "ΚΑΙΡΟΣ / ΑΤΛΑΝΤΑΣ ΣΥΝΘΕΣΗΣ")
        if fid=="N04":
            pdf.setFillColor(HexColor(BG));pdf.rect(45,16,450,18,fill=1,stroke=0)
            pdf.setFillColor(HexColor(MUTED));pdf.setFont("DVS",7.4)
            pdf.drawString(47,24,"Καιρός · αποτελέσματα συνθετικής επικύρωσης · 29 Νοεμβρίου 2026")
        y=atlas.draw_p(pdf,fid+"  "+TITLES[fid],47,779,size=21,bold=True)
        factor=atlas.CW/d.width
        pdf.saveState();pdf.translate(47,y-38-d.height*factor);pdf.scale(factor,factor);renderPDF.draw(d,pdf,0,0);pdf.restoreState()
        y-=d.height*factor+68
        for txt in explanations[fid]:
            y=atlas.draw_p(pdf,txt,47,y,size=11)-16
        pdf.showPage()
    pdf.save()
    meta=HERE/"output"/"metadata";meta.mkdir(parents=True,exist_ok=True)
    (meta/"new-figures.json").write_text(json.dumps(figure_metadata(),ensure_ascii=False,indent=2),encoding="utf-8")

if __name__=="__main__":main()

