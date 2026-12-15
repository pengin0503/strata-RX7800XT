import numpy as np
from terminal.tools.ple_q8_fit import (
    _as_bf16_image, _round_int8, _SCALE_NEIGHBORS, encode_projected_q8_0,
)

def _raw_bf16(raw, dim):
    return (np.frombuffer(raw, dtype='<u2').astype('<u4') << 16).view('f4').astype('f8').reshape(-1, dim)

def _unpack(blob, dim):
    b = np.frombuffer(blob, dtype='u1').reshape(-1, dim//32, 34)
    d = b[:,:,:2].copy().view('<f2').reshape(len(b), -1)
    q = b[:,:,2:].view('i1').reshape(-1, dim).copy()
    return b, d, q

def _score(e, key, val):
    return np.column_stack([np.square(e).sum(1), ((e@key)*e).sum(1), ((e@val)*e).sum(1)])

def refined(raw, key, val, baseline=None):
    dim = key.shape[0]
    x = _raw_bf16(raw, dim)
    baseline = encode_projected_q8_0(raw, key, val) if baseline is None else baseline
    packed, d, q = _unpack(baseline, dim)
    encoded = d.astype('f8').repeat(32, 1) * q
    bf = _as_bf16_image(encoded).astype('f8')
    gates = np.column_stack([_score(encoded-x, key, val), _score(bf-x, key, val)])
    # No division by zero, and no scale-dependent floor: an exactly matched metric
    # is simply excluded from ranking and still has to pass the guard.
    weights = np.divide(1., gates, out=np.zeros_like(gates), where=gates > 0)
    for block in range(dim//32-1, -1, -1):
        c = slice(block*32,block*32+32)
        e, f = encoded-x, bf-x
        bits = d[:,block].view('<u2').astype('i4')
        exact_x = x[:,c]
        errs0 = np.column_stack([np.square(e[:,c]).sum(1), np.square(f[:,c]).sum(1)])
        best = np.zeros(len(x))
        next_d, next_q = d[:,block].copy(), q[:,c].copy()
        gradients = None
        for s in _SCALE_NEIGHBORS:
            for step in (-s, s):
                D = (bits+step).clip(1, 0x7bff).astype('<u2').view('<f2')
                Q = _round_int8(exact_x / D.astype('f8')[:,None])
                Z = Q * D.astype('f8')[:,None]
                Zb = _as_bf16_image(Z).astype('f8')
                raw = np.column_stack([np.square(Z-exact_x).sum(1),np.square(Zb-exact_x).sum(1)]) - errs0
                ids = np.flatnonzero((raw <= 0).all(1) & (bits != 0) & (D != d[:,block]))
                if not ids.size: continue
                if gradients is None:
                    gradients = (e@key[:,c], e@val[:,c], f@key[:,c], f@val[:,c])
                dp, db = Z[ids]-encoded[ids,c], Zb[ids]-bf[ids,c]
                def change(delta, g, mat):
                    return ((2*g[ids] + delta@mat[c,c])*delta).sum(1)
                delta = np.column_stack([raw[ids,0],change(dp,gradients[0],key),change(dp,gradients[1],val),
                                        raw[ids,1],change(db,gradients[2],key),change(db,gradients[3],val)])
                gain = (-delta*weights[ids]).sum(1)
                choose = (delta<=0).all(1) & np.isfinite(gain) & (gain>best[ids])
                keep = ids[choose]
                next_d[keep], next_q[keep], best[keep] = D[keep], Q[keep], gain[choose]
        d[:,block], q[:,c] = next_d, next_q
        encoded[:,c] = next_d.astype('f8')[:,None] * next_q
        bf[:,c] = _as_bf16_image(encoded[:,c])
    final = np.column_stack([_score(encoded-x, key, val), _score(bf-x, key, val)])
    keep = np.isfinite(final).all(1) & (final <= gates).all(1)
    result = packed.copy()
    result[keep,:,:2] = d.view('u1').reshape(-1,dim//32,2)[keep]
    result[keep,:,2:] = q.reshape(-1,dim//32,32).view('u1')[keep]
    return result.tobytes()

def decode(blob, dim):
    _, d, q = _unpack(blob, dim)
    return d.astype('f8').repeat(32,1)*q
