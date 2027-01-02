"""Stage 148: after training, how much of the output groups' excitatory input comes from the right and the wrong spots?
Two-lesson task, 8 spare cultures (seeds 100-107)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from organoid_steps import *
def f(seed):
    c=grown(seed);c.run(1000,plastic=False);lay=setup(c,seed,'lessons');els,G,cross=lay
    near=[np.hypot(*(c.pos-c.el_pos[e]).T)<120 for e in els]
    def tot(x):
        r=np.zeros(2)
        for s in range(4):
            for g in (0,1): r[int(g==(s%2)^cross[s//2])]+=x.w[x.ee&near[s][x.pre]&np.isin(x.post,G[g])].sum()
        into=x.w[x.ee&np.isin(x.post,np.concatenate(G))].sum()
        return r[1]/into,r[0]/into
    o=[tot(c)];h=copy.deepcopy(c);by_hand(h,lay);o.append(tot(h))
    for grow in (None,GROW):
        d=copy.deepcopy(c);play(d,lay,Lessons(np.random.default_rng(7+seed)),np.random.default_rng(8+seed),1800,'dopamine',grow=grow);o.append(tot(d))
    return o
if __name__ == "__main__":
    with Pool(4) as p: R=np.array(p.map(f,range(100,108),chunksize=1))
    for n,x,e in zip(('grown','by hand','dopamine','dopamine+grow'),R.mean(0),R.std(0,ddof=1)/8**.5): print(n,'share of input from right spots %.3f (%.3f), wrong %.3f (%.3f)'%(x[0],e[0],x[1],e[1]))
