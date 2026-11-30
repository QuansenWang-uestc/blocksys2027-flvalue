import json,glob,numpy as np
for f in sorted(glob.glob('results/scal/*.json')):
    d=json.load(open(f))
    for x in d['rows']:
        if 'ref_record' not in x: continue
        r=x['ref_record']; ref=np.array(r['ref']); ps=np.array(r['phi_s']); res=ref-ps
        n=len(ref); c=ps-ps.mean(); rc=res-res.mean()
        g=(c@rc)/(c@c); R2=1-((rc-g*c)**2).sum()/(rc**2).sum()
        refvar=np.array(r['ref_var']).sum()
        print(f.split('/')[-1][:14], r['round'], r['utility'], 'relOA=%.3f relOArenorm=%.3f gamma=%.2f R2=%.2f refnoise=%.3f'%(np.linalg.norm(res)/np.linalg.norm(ref), np.linalg.norm(rc)/np.linalg.norm(ref), g, R2, np.sqrt(refvar)/np.linalg.norm(ref)))
