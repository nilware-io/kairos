"""Verify the volume, navigation, byte-exact author sources and a clean rebuild."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from pypdf import PdfReader


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same_rasters(first_path, second_path):
    with pdfium.PdfDocument(first_path) as first, pdfium.PdfDocument(second_path) as second:
        assert len(first) == len(second)
        for i in range(len(first)):
            a, b = first[i], second[i]
            x, y = a.render(scale=1.0), b.render(scale=1.0)
            try:
                if not np.array_equal(x.to_numpy(), y.to_numpy()):
                    raise AssertionError(f"Raster mismatch at {first_path.name} page {i+1}")
            finally:
                x.close()
                y.close()
                a.close()
                b.close()
        return len(first)


def texts(s):
    return re.sub(r"\s+", "", s or "")


def internal_targets(reader, page_index):
    targets=[]
    for ref in reader.pages[page_index].get("/Annots",[]):
        annot=ref.get_object()
        dest=annot.get("/Dest") or annot["/A"]["/D"]
        targets.append(reader.get_page_number(dest[0].get_object())+1)
    return targets


def make_report(root, rebuilt):
    source_hashes = {
        "Καιρός Ο5α.md": "4922c349aa708b8def338d9f5b8bc5c04b2939c025f16663f7aad38ec1a86e35",
        "Καιρός πρωτότυπο Ο5α.md": "bca838456f4ac288fb6ea4db75f62ef8661d950dea6c814ac47aa607c7882e32",
    }
    for name, digest in source_hashes.items():
        assert sha(root/"sources"/name)==digest,name
    prototype=source_hashes["Καιρός πρωτότυπο Ο5α.md"]
    assert sha(root/"prototypo.md")==prototype
    manifest=json.loads((root/"metadata/manifest.json").read_text(encoding="utf8"))
    pub=root/"Kairos-O5a.pdf"
    reader=PdfReader(pub)
    total=len(reader.pages)
    assert total==manifest["pages"]
    assert reader.page_labels==[str(n) for n in range(1,total+1)]
    assert "ο5α" in reader.pages[0].extract_text().lower()
    assert "εριεχόμενα" in reader.pages[1].extract_text()
    alltext=[p.extract_text() for p in reader.pages]
    assert not any("chatgpt.com/library" in p for p in alltext)
    assert manifest["items"][-1]["id"]=="CHANGES"
    assert "ο5α" in alltext[-1].lower()
    cursor=1
    parts={}
    for item in manifest["items"]:
        pid=item["id"]
        a,b=item["start_page"],item["end_page"]
        assert a==cursor and b>=a,(pid,a,b,cursor)
        cursor=b+1
        packed=PdfReader(root/f"papers/{pid}.pdf")
        expected=[str(i) for i in range(a,b+1)]
        assert packed.page_labels==expected and len(packed.pages)==len(expected),pid
        parts[pid]=(a,b)
    assert cursor==total+1
    order=list(parts)
    start=order.index("R00")
    assert order[start:start+3]==["R00","L00","SRC"]
    assert sha(root/"papers/SRC.md")==sha(root/"metadata/prototype-greek.md")
    a,b=parts["SRC"]
    appendix="".join("".join(s.strip().splitlines()[3:-1]) for s in alltext[a-1:b])
    sys.path.insert(0,str(root/"reproduce"))
    from volume_o5a import source_lines
    expected_source="".join(line for style,line in source_lines((root/"metadata/prototype-greek.md").read_text(encoding="utf8")))
    assert texts(appendix)==texts(expected_source), "Edited Greek reading differs from the printed appendix"
    assert len({f["id"] for f in manifest["figures"]})==len(manifest["figures"])
    tstart=manifest["toc_start"]-1
    toc=PdfReader(root/"contents.pdf")
    assert len(toc.pages)==manifest["toc_pages"]
    checked=[]
    for n in range(len(toc.pages)):
        targets=internal_targets(reader,tstart+n)
        packed=[]
        for ref in toc.pages[n].get("/Annots",[]):
            obj=ref.get_object()["/A"]
            assert str(obj["/S"])=="/GoToR"
            rel=Path(str(obj["/F"]))
            assert (root/rel).is_file(),rel
            start,end=parts[rel.stem]
            physical=start+int(obj["/D"][0])
            assert start<=physical<=end
            packed.append(physical)
        assert targets==packed,(n,targets,packed)
        checked+=targets
    needed={a for a,b in parts.values()}|{x["start_page"] for x in manifest["figures"]}
    assert needed.issubset(set(checked)),sorted(needed-set(checked))
    for row in manifest["figures"]:
        for ext in ("pdf","svg"):
            assert (root/f"figures/{row['id']}.{ext}").is_file()
    report=dict(volume_pages=total,volume_sha256=sha(pub),parts=len(parts),atlas_diagrams=len(manifest["figures"]),
                toc_destinations_checked=len(checked),all_part_and_figure_starts_linked=True,
                canonical_source_sha256=source_hashes,edited_prototype_pdf_verified_ignoring_whitespace=True)
    if rebuilt:
        regenerated=root/"rebuilt/Kairos-O5a.pdf"
        other=PdfReader(regenerated)
        assert other.page_labels==reader.page_labels
        assert len(other.pages)==total
        assert all(texts(a)==texts(b.extract_text()) for a,b in zip(alltext,other.pages))
        assert manifest==json.loads((root/"rebuilt/manifest.json").read_text(encoding="utf8"))
        report["volume_pages_compared_at_72_dpi"]=same_rasters(pub,regenerated)
        for row in manifest["figures"]:
            fid=row["id"]
            assert same_rasters(root/f"figures/{fid}.pdf",root/f"rebuilt/figures/{fid}.pdf")==1
        report["figure_pdfs_compared_at_72_dpi"]=len(manifest["figures"])
        report["all_comparisons_identical"]=True
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("package",type=Path)
    p.add_argument("--rebuilt",action="store_true")
    p.add_argument("--report",type=Path)
    args=p.parse_args()
    result=make_report(args.package.resolve(),args.rebuilt)
    dump=json.dumps(result,ensure_ascii=False,indent=2)
    if args.report:
        args.report.write_text(dump+"\n",encoding="utf8")
    print(dump)
