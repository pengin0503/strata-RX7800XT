"""Budget sensitivity, not a prediction. Hypothetical J equal-size rows, no actual ID map."""
import itertools, json, math
from pathlib import Path
J,V=95324,248320
F=8*V+256
W=67361280
LUT=576 # P5, 32 x 16 signed bytes + 32 widths + 32B padding
Mi=2**20
def charge(n,z,sector=0,cold=0,split=1):
    # cap lookups charged as external traffic in B/row. split: independent packed-Q4 repeat factor.
    if not n:return (0,0)
    zr=math.ceil(z/sector)*sector if sector else z
    return n*(1680-z)-F-LUT,n*(split*1024+zr+cold-1680)+F+LUT
def threshold(R,extra_us=50,head_GBs=400,pcie_GBs=20,goal_us=0):
    # Saved bytes here must be on critical path, not merely avoided H2D bytes.
    add=R/(1000*head_GBs)+extra_us
    return {"added_us":add,"need_exposed_transfer_MiB":(add+goal_us)*pcie_GBs*1000/Mi}
def curve(z):
    out=[]
    for n in [0,32768,65536,J]:
        g,r=charge(n,z)
        out.append(dict(rows=n,gross_MiB=g/Mi,incremental_read_MiB=r/Mi,net_with_state_MiB=(g-W)/Mi))
    g,r=charge(J,z)
    readings={}
    for key,cost in (("ideal",r),("z_64B_round",charge(J,z,sector=64)[1]),
                     ("packed_Q4_independent_tiles",charge(J,z,split=2)[1]),
                     ("LUT_64_uncached_B_per_row",charge(J,z,cold=64)[1])):
        readings[key]={"extra_read_MiB":cost/Mi,
          "bandwidth_only_us_400":cost/400000,
          "plus50us":threshold(cost),
          "plus50us_and_goal_1pct_of_18ms":threshold(cost,goal_us=180)}
    return dict(z_B=z,curve=out,read_penalty_at_J=readings,
                rows_to_fund_W_only=math.ceil((W+F+LUT)/(1680-z)))
def select(rows,need,unit,benefits,traffic_limit,penalty,meta=F+LUT):
    # Homogeneous reader cost: sort by z, more bytes saved also means fewer bytes read.
    best=(0,0,0,0)
    g,r=-meta,meta
    for i,z in enumerate(sorted(rows),1):
        g+=1680-z; r+=z-656
        if g<need or r>traffic_limit:continue
        slot=(g-need)//unit
        gain=benefits[min(slot,len(benefits)-1)]-penalty(r,i)
        if gain>best[0]:best=(gain,i,g,r)
    return best
def proof():
    vals=[896,912,928,960,976,1008,1040,1056]
    cases=0
    # Deliberately nonmonotone measured refill savings and steps, no linear cache assumption.
    for need,cap,benefit in itertools.product([0,960,1056,2048],[0,1024,2048,8192],
                              [[0,0,0,0],[0,10,9,12],[0,0,9,9]]):
        pen=lambda r,n:r/1200+n*.25
        answer=select(vals,need,1024,benefit,cap,pen,meta=80)
        # With nonmonotone benefits a nonprefix option can land on a better lower step.
        # Enumerate all to count possible failures; use a monotone lower envelope in deployment.
        exhaustive=0
        for mask in range(1,1<<len(vals)):
            use=[v for i,v in enumerate(vals) if mask>>i&1]
            g=sum(1680-z for z in use)-80
            r=sum(z-656 for z in use)+80
            if g>=need and r<=cap:
                exhaustive=max(exhaustive,benefit[min((g-need)//1024,3)]-pen(r,len(use)))
        if all(a<=b for a,b in zip(benefit,benefit[1:])):
            assert abs(answer[0]-exhaustive)<1e-9
            cases+=1
    # Counterexample: a larger freed capacity with compulsory adoption can be worse.
    # For optional slots, do NOT force all available slots into service.
    z=[896,976]
    f=lambda r,n:r/100
    v=select(z,0,370,[0,7,0],2000,f,meta=0)
    # The 976-B row alone frees 704 B (one unit) and costs 3.2; 896 frees two but payoff is 0.
    other=7-f(976-656,1)
    assert v[0]==0 and other>0
    assert select(z,0,370,[0,0,0],2000,f,meta=0)[0]==0
    return dict(exhaustive_monotone_cases=cases,subsets_each=256,
                forced_nonmonotone_counterexample=dict(prefix=v[0],nonprefix=other))
def q4():
    lines=[]
    for s in range(8):
        inds=set()
        for i in range(256):
            g,b=divmod(8*s+i//32,16)
            h,j=divmod(i%16,8)
            inds.add(512*(g//2)+32*b+16*h+8*(g%2)+j)
        assert len(inds)==128
        lines.append({i//64 for i in inds})
    return dict(unique_64B_lines=len(set().union(*lines)),independent_256_tiles_64B_lines=sum(map(len,lines)))
if __name__=="__main__":
    p=json.loads(Path(__file__).with_name("palette.json").read_text())["holdout"]["codecs"]
    d=p["orig"]["extra_B_before_directory"]
    held={}
    for key,a in p.items():
        saved=d-a["extra_B_before_directory"]
        held[key]=dict(overhead_reduction_pct=100*saved/d,mean_lower_read_B=saved/512,
            reduction_pct_whole_selected_target=100*saved/(d+512*1680),
            mean_z64_lower_read_B=(p['orig']['z64_B']-a['z64_B'])/512,
            max_fraction_LUT_bytes_uncached_for_gain_if_2176_per_row=saved/512/2176)
    print(json.dumps(dict(derivation_only=True,j=J,directory_B=F,table_B=LUT,held=held,
      q4=q4(),native_vs_q4=dict(Q6_extra_per_draft_pass_B=528*J,Q6_extra_for_two_draft_passes_B=1056*J,
                               Q6_shared_saved_vs_independent_Q4_B=1152*J,Q6_shared_saved_vs_copied_Q6_B=1680*J,
                               Q4_two_draft_one_verify_B=1680*V+2304*J,shared_Q6_two_draft_one_verify_B=1680*V+3360*J),
      hypothetical=[curve(z) for z in (896,912,928,960,976)],enumeration=proof()),sort_keys=True,indent=2))
