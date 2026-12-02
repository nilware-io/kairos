# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import stage1b, collections, statistics
from pathlib import Path
jumps=0; tot=0; firsts=collections.Counter(); lead=[]; trail=[]; within=[]; nchap=0; dup=0; noleadsil=0; notrailsil=0
for name in stage1b.VALID_SETS:
    for path in sorted((stage1b.ALIGN/name).glob('*/*/*.alignment.txt')):
        if path.name != f"{path.parent.parent.name}-{path.parent.name}.alignment.txt": continue
        utts=stage1b.read_chapter(path); nchap+=1
        nums=[int(u[0].split('-')[-1]) for u in utts]
        firsts[nums[0]]+=1
        for a,b in zip(nums,nums[1:]):
            tot+=1
            if b!=a+1: jumps+=1
        for uid,items in utts:
            if items[0][0]=='' : lead.append(items[0][2]-items[0][1])
            else: noleadsil+=1
            if items[-1][0]=='': trail.append(items[-1][2]-items[-1][1])
            else: notrailsil+=1
            for w,s,e in items[1:-1]:
                if w=='': within.append(e-s)
print('chapters',nchap,'utt transitions',tot,'non-consecutive uid transitions',jumps)
print('first utt number counts', firsts.most_common(5))
q=lambda v:[round(x,3) for x in statistics.quantiles(v,n=10)]
print('lead sil n',len(lead),'deciles',q(lead),'no lead sil',noleadsil)
print('trail sil n',len(trail),'deciles',q(trail),'no trail sil',notrailsil)
print('within-utt sil n',len(within),'deciles',q(within))
