#!/usr/bin/env python3
"""S1 run 3 check: can the Stage 81 hippocampus chain on its own? Words in ONE code (key and content), each recall
is the next cue (identity) or goes through a learned map (learned). No cortex. Usage: MODE STEPS PRETRAIN(0/1)
(run from synthetic-connectome/). Result 17 Dec: identity, 3000 batches: 1 link 100 %, 2 links 88 %, 3 links 83 %."""
import sys,torch,numpy as np,torch.nn as nn,torch.nn.functional as F,time,json
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
import hippo_wired as hw, wired_study as ws, wired_hippo as wh
torch.set_num_threads(1); torch.manual_seed(0)
mode=sys.argv[1]; steps=int(sys.argv[2]); pre=int(sys.argv[3])
chain=ws.Chain(version=2); D=chain.D; E=48
core=hw.build_core(torch,E,0)
emb=nn.Linear(D,E)                      # one word space for things, containers, places
cue_rec=nn.Linear(E,E); ans=nn.Linear(E,7)
mods=[core,emb,ans]+([cue_rec] if mode=="learned" else [])
opt=torch.optim.Adam([p for m in mods for p in m.parameters()],1e-3)
if pre: print(hw.pretrain_loop(torch, core, F.normalize(torch.randn(2000,E),dim=-1), steps=1500), flush=True)
def fwd(st,q,hops=4):
    B=q.shape[0]; mem=core.new_memory(B)
    for i in range(st.shape[0]):
        pres=(st[i].abs().sum(1,keepdim=True)>0).float()
        core.store(mem,emb(st[i][:,:D]),emb(st[i][:,D:2*D]),pres)
    cue=emb(q[:,:D]); lg=[]
    for h in range(hops):
        rec,_=core.recall(mem,cue); lg.append(ans(rec))
        cue = cue_rec(rec) if mode=="learned" else rec
    return torch.logsumexp(torch.stack(lg),0)
rng=np.random.default_rng(0); rv=np.random.default_rng(9)
val=[wh.make_batch(chain,rv,256,(0,1,2))]
t=time.time()
for s in range(1,steps+1):
    stage=min(2,3*(s-1)//steps)
    st,q,y,_=wh.make_batch(chain,rng,32,tuple(range(stage+1)))
    loss=F.cross_entropy(fwd(st,q),y); opt.zero_grad(); loss.backward(); opt.step()
    if s%500==0:
        with torch.no_grad():
            st,q,y,dep=val[0]; ok=(fwd(st,q).argmax(1)==y).float()
            print(mode,pre,s,stage,round(loss.item(),3),{d+1:round(float(ok[torch.tensor(dep==d)].mean()),2) for d in (0,1,2)},round(time.time()-t),flush=True)
