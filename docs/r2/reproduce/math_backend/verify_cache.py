"""Verify relocated, cache-only math; optionally produce a vector gallery PDF."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,help="Optional native-vector equation gallery PDF")
    parser.add_argument("--report",type=Path,help="Optional JSON verification report")
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    import math_r2 as math
    from pypdf import PdfReader
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4
    manifest=json.loads((root/"assets/manifest.json").read_text(encoding="utf8"))
    for name,expected in manifest["files"].items():
        actual=hashlib.sha256((root/"assets"/name).read_bytes()).hexdigest()
        if actual!=expected:raise RuntimeError("Frozen asset checksum mismatch: "+name)
    requests=json.loads((root/"assets/requests.json").read_text(encoding="utf8"))
    portable=json.loads((root/"assets/index.json").read_text(encoding="utf8"))
    if any(Path(r["pdf"]).is_absolute() or ":" in r["pdf"] for r in portable.values()):
        raise RuntimeError("Absolute asset path found")
    os.environ.pop("KAIROS_MATH_REBUILD",None)
    def forbidden(*args,**kwargs):raise RuntimeError("Cache-only verifier attempted an external process")
    subprocess.run=forbidden
    subprocess.Popen=forbidden
    assets=math.prepare_equations(requests)
    pdfs={}
    for request,asset in zip(requests,assets):
        if request["key"]!=asset["key"]:raise RuntimeError("Equation key mismatch")
        path=Path(asset["pdf"]).resolve()
        if not path.is_relative_to(root):raise RuntimeError("Asset escaped extracted directory")
        if path not in pdfs:pdfs[path]=PdfReader(path)
        page=pdfs[path].pages[asset["page_index"]]
        if abs(float(page.mediabox.width)-asset["width"])>0.01:raise RuntimeError("Equation width mismatch")
        if abs(float(page.mediabox.height)-asset["height"])>0.01:raise RuntimeError("Equation height mismatch")
        if not page.get_contents().get_data():raise RuntimeError("Empty equation page")
    try:
        math.get_asset(r"\mathrm{deliberatelyMissingPortableCheck}_{927431}",maxwidth=333,font_size=12)
    except math.TeXError as error:
        if "Cache-only math" not in str(error):raise
    else:raise RuntimeError("An absent key did not fail closed")
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        c=canvas.Canvas(str(args.output),pagesize=A4);y=802
        for asset in assets:
            if y-asset["height"]-25<40:c.showPage();y=802
            c.setFont("Helvetica",6);c.drawString(40,y,asset["key"]);y-=10
            math.draw_pdf(c,asset["pdf"],40,y-asset["height"],asset["width"],asset["height"],page_index=asset["page_index"])
            y-=asset["height"]+15
        c.save()
    result={"passed":True,"entries":len(assets),"pdf_files":len(pdfs),
            "display_entries":sum(a["display"] for a in assets),
            "inline_entries":sum(not a["display"] for a in assets),
            "relocatable_paths":True,"frozen_checksums":True,
            "external_processes_disabled":True,"missing_key_rejected":True,
            "gallery_rendered":bool(args.output)}
    if args.report:args.report.write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result))
    return result


if __name__=="__main__":main()
