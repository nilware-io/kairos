"""Explicitly render changed/new requests using public npm packages."""
import argparse
import json
import os
from pathlib import Path
import math_r2


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests",type=Path,help="JSON list of {tex,maxwidth,font_size,display}")
    args=parser.parse_args()
    requests=json.loads(args.requests.read_text(encoding="utf8"))
    os.environ["KAIROS_MATH_REBUILD"]="1"
    assets=math_r2.prepare_equations(requests)
    print(json.dumps({"ready":len(assets),"keys":[a["key"] for a in assets]}))
