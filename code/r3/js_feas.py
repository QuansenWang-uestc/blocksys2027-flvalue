import json,glob,numpy as np,collections
agg=collections.defaultdict(list)
for f in sorted(glob.glob('results/scal/*.json')):
    d=json.load(open(f)); rows=d['rows']; n=len(d['kind'])
    refs={(x['ref_record']['round'],x['ref_record']['utility']):x['ref_record'] for x in rows if 'ref_record' in x}
    est=collections.defaultdict(list)
    for x in rows:
        if 'method' in x: est[(x['round'],x['utility'],x['method'],x['B'])].append(np.array(x['est']))
    for (t,u),r in refs.items():
        ref=np.array(r['ref']); rv=np.sum(r['ref_var']); ps=np.array(r['phi_s']); gain=r['gain']; nr2=ref@ref
        err=lambda e: max((e-ref)@(e-ref)-rv,0)/nr2
        oar=ps+(gain-ps.sum())/n
        agg[(n,u,'oa_renorm',0)].append(err(oar))
        for B in d['budgets']:
            E=est[(t,u,'cv',B)]; R=np.array([e-ps for e in E])
            S2=R.var(0,ddof=1).sum()  # noise trace across reps (feasibility proxy)
            for e in E:
                rh=e-ps; mu=rh.mean(); dev=rh-mu
                c=max(0,1-S2/(dev@dev))
                agg[(n,u,'cv',B)].append(err(e)); agg[(n,u,'js',B)].append(err(ps+mu+c*dev))
            for m in ['mc','kernel','gtg','tmc','anti']:
                for e in est[(t,u,m,B)]:
                    agg[(n,u,m,B)].append(err(e)); 
                    agg[(n,u,m+'_renorm',B)].append(err(e+(gain-e.sum())/n))
for n in (50,100):
  for u in ('acc','loss'):
    print(n,u,'oa_renorm %.3f'%np.sqrt(np.mean(agg[(n,u,'oa_renorm',0)])))
    for B in (2*n,5*n,10*n,20*n):
        print('  B=%d '%B+' '.join('%s=%.3f'%(m,np.sqrt(np.mean(agg[(n,u,m,B)]))) for m in ['cv','js','mc_renorm','anti_renorm','tmc_renorm','gtg_renorm','kernel']))
