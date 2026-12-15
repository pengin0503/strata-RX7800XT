import argparse
import hashlib
from pathlib import Path
import time
import numpy as np
from terminal.tools.ple_q8_fit import _as_bf16_image,encode_projected_q8_0,projection_grams
from refine import _raw_bf16,decode,refined

def run(panel, data):
    r=data/'r2'
    heads=[0,10000019,20000098,30000201,40000322,50000461,60000602,70000771,
           80000960,90001183,100001412,110001659,120001912,130002173,140002444,150002747]
    data_sets={
      'develop':[(data/f'ple.{i}.bin',row) for i,row in enumerate([0,250005,625014,1249964])],
      'prior':[(data/f'held.{i}.bin',row) for i,row in [(5,6666816),(63,79168440),(79,99168888),(127,159170232)]],
      'fresh':[(r/f'fresh.{i}.bf16',1250028*i+(1250028*3)//7) for i in (11,23,44,61,96,115)]}
    if panel=='calibration':
      eval_sets=['develop','prior']; channels=(0,)
    elif panel=='holdout':
      eval_sets=['fresh']; channels=(0,1)
    else:
      raise ValueError(panel)
    G=[projection_grams(((r/f'{tag}.{i}.0.bf16').read_bytes() for i in range(4)),16,128) for tag in ('key','value')]
    W={(tag,ch):np.concatenate([_raw_bf16((r/f'{tag}.{i}.{ch}.bf16').read_bytes(),2048)
                                for i in range(4)]) for tag in ('key','value') for ch in channels}
    def score(d, src, sl):
        residuals=(d-src, _as_bf16_image(d).astype('f8')-src)
        scores=[]
        for e in residuals:
            scores.append(np.square(e).sum(1))
            scores.extend(np.square(e @ W[tag,ch][:,sl].T).sum(1)
                          for ch in channels for tag in ('key','value'))
        return np.column_stack(scores)
    print('panel, metric order:',['raw','K0','V0',*(['K1','V1'] if channels==(0,1) else [])],'then BF16')
    for name in eval_sets:
        ss0=[];ss1=[];old_hash=hashlib.sha256();new_hash=hashlib.sha256()
        for path,row in data_sets[name]:
            h=np.searchsorted(heads,row,side='right')-1; sl=slice(h*128,(h+1)*128)
            raw=path.read_bytes(); source=_raw_bf16(raw,128)
            old=encode_projected_q8_0(raw,G[0][h],G[1][h])
            start=time.perf_counter()
            cand=refined(raw,G[0][h],G[1][h],old)
            took=time.perf_counter()-start
            assert len(cand)==len(old)==len(source)*136
            A,B=score(decode(old,128),source,sl),score(decode(cand,128),source,sl)
            ss0.append(A);ss1.append(B)
            old_hash.update(old); new_hash.update(cand)
            print(path.name,'head',h,'changed',int(np.any(A!=B,axis=1).sum()),'ms',round(took*1000,3),
                  'delta %',np.round(100*(1-B.sum(0)/A.sum(0)),5),
                  'regressed',(B>A+1e-13).sum(0))
        A,B=np.concatenate(ss0),np.concatenate(ss1)
        print('suite',name,'N',len(A),'changed',int(np.any(A!=B,axis=1).sum()),
              'total v1',A.sum(0),'candidate',B.sum(0),'gain %',(100*(1-B.sum(0)/A.sum(0))),
              'regressed',(B>A+1e-13).sum(0),'worst deltas',np.max(B-A,axis=0))
        print('sha256',old_hash.hexdigest(),new_hash.hexdigest())
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--panel',choices=('calibration','holdout'),required=True)
    args.add_argument('--data', type=Path, required=True, help='Local directory of the public checkpoint slices')
    cfg = args.parse_args()
    run(cfg.panel, cfg.data)
