"""Pre-register distinguishing probes for scalar LDS reads. No GPU execution."""
import json,numpy as np
from braid_phase import PHASES,totals
def controls():
    u=np.arange(32)
    yield 'stride1',u
    yield 'broadcast',u*0
    for stride in (32,64):
        for b in range(5):
            yield 's%d_bit%d'%(stride,b),(u&~(1<<b))+stride*((u>>b)&1)
def trial():
    z={};base=None
    for name,v in controls():
        # One read repeated 8x, matching P columns, normalized by the conflict-free pattern.
        c=totals(np.broadcast_to(v,(1,8,32)))[0,:-1]
        if base is None:base=c
        assert np.all(c%base==0)
        z[name]=(c//base).tolist()
    signs=dict(zip(PHASES,map(list,zip(*z.values()))))
    assert len({tuple(s) for s in signs.values()})==len(PHASES)
    return {'note':'peak proxies normalized by stride1, not cycle predictions','order':list(z),'signatures':signs}
if __name__=='__main__':
    print(json.dumps(trial(),indent=2))
