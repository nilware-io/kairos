# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import torch, math, collections
import stage1b
P=torch.load(str(__import__('stage1b').CACHE / 's3_probe.pt'),weights_only=False)
dv=stage1b.load('valid'); ds=stage1b.load('valid_shuffled')
print('ids eq', torch.equal(dv['ids'],ds['ids']), torch.equal(P['ids'],dv['ids']), 'u_off eq', torch.equal(dv['u_off'],ds['u_off']))
print('tau_real eq', torch.equal(P['tau_real'],dv['tau']), 'tau_shuf eq', torch.equal(P['tau_shuf'],ds['tau']))
print('uflag eq', torch.equal(dv['uflag'],ds['uflag']), 'uflag diff frac', (dv['uflag']!=ds['uflag']).float().mean().item())
print('ties', dv['ties'], ds['ties'])
for s in range(3):
    a=P['nats'][f'next_shuffled:{s}:own']; b=P['nats'][f'next:{s}:real']
    m=~torch.isnan(a)&~torch.isnan(b)
    print(s,'scored',int(m.sum()),'nan a',int(torch.isnan(a).sum()),'nan b',int(torch.isnan(b).sum()),'means',a[~torch.isnan(a)].mean().item(),b[~torch.isnan(b)].mean().item(),'N1',(a[m]-b[m]).mean().item())
# which units are unscored
a=P['nats']['next:0:real']; nanu=torch.isnan(a).nonzero().flatten()
uo=dv['u_off']; firsts=set(uo[:-1].tolist())
print('unscored are first-of-seg', all(int(u) in firsts for u in nanu), len(nanu))
# multiset of gaps per segment
seg=P['seg']; k=P['k']; w=P['w_idx']
wi=(k==0)&(w>=1)
bad=0; badd=0
gr=P['gap_real'][wi]; gs=P['gap_shuf'][wi]; sg=seg[wi]
tr=P['tau_real'][wi]; ts=P['tau_shuf'][wi]
# per-unit dur check: onset diff minus gap
tr0=P['tau_real'][k==0]; ts0=P['tau_shuf'][k==0]; s0=seg[k==0]; w0=w[k==0]
for S in torch.unique(sg).tolist():
    m=sg==S
    if not torch.allclose(gr[m].sort().values, gs[m].sort().values, atol=1e-9): bad+=1
print('segments with gap multiset mismatch', bad, 'of', len(torch.unique(sg)))
# durations: onset(w)-onset(w-1)-gap(w)
def durs(t0,g):
    return t0[1:]-t0[:-1]
same=(s0[1:]==s0[:-1])
dr=(tr0[1:]-tr0[:-1])[same]-gr  # aligned? check lengths
print(len(dr) if dr.shape==gr.shape else ('shape',dr.shape,gr.shape))
dsh=(ts0[1:]-ts0[:-1])[same]-gs
print('dur real vs shuf max abs diff', (dr-dsh).abs().max().item(), 'vs dur_prev', (dr-P['dur_prev'][wi]).abs().max().item())
print('segment total time same', )
