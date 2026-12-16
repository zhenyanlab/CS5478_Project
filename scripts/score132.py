"""Identical train-only ridge diagnostics on the exported V128 and V132 representations."""
from probe131 import join,ROOT,OUT,sha,read,ridge,measure,np,csv,json
from accept120 import verify_model

def evaluate(sequence=False,timing=False,choice=False,scratch=False,joint=False,track=False):
    RESULT=OUT.parent/('mt134' if timing else 'mt133' if sequence else 'mt132')
    model=ROOT/('lead134' if timing else 'sequence133' if sequence else 'multi132')
    if choice:RESULT,model=OUT.parent/'mt135',ROOT/'choice135'
    if scratch:RESULT,model=OUT.parent/'mt137',ROOT/'scratch137'
    if joint:RESULT,model=OUT.parent/'mt138',ROOT/'joint138'
    if track:RESULT,model=OUT.parent/'mt139',ROOT/'track139'
    info=verify_model(model)
    raw,plan,errors=join(ROOT,OUT)
    features=model/'features.npz'
    assert sha(features) in (RESULT/'features.log').read_text(encoding='utf8')
    with np.load(features) as f:new=dict(f)
    assert str(new['model'])==info['weights'] and str(new['cache'])==info['cache_digest']
    assert str(new['plan'])==info['plan']
    np.testing.assert_array_equal(new['meta'],raw['meta'])
    m=raw['meta'];y=raw['y'];u=raw['expert']
    targets=np.c_[raw['current'],y[:,:9],y[:,21:24],y[:,9:18],y[:,18:21]]
    train=~np.isin(m[:,0],plan['validation'])
    ids,tick,remaining,close=m[~train].T
    assert len(ids)==2774 and len(set(ids))==500 and close.sum()==705
    rows=[];report={}
    cases=[('V128',raw),('V132',new)]
    if sequence or timing or choice or scratch or joint or track:
        baseline=ROOT/('sequence133' if timing else 'multi132')
        if choice:baseline=ROOT/'lead134'
        if scratch:baseline=ROOT/'choice135'
        if joint:baseline=ROOT/'scratch137'
        if track:baseline=ROOT/'joint138'
        with np.load(baseline/'features.npz') as f:old=dict(f)
        assert str(old['model'])==sha(baseline/'catch.pt')
        np.testing.assert_array_equal(old['meta'],raw['meta'])
        cases=[('V133',old),('V134',new)] if timing else [('V132',old),('V133',new)]
        if choice:cases=[('V134',old),('V135',new)]
        if scratch:cases=[('V135',old),('V137',new)]
        if joint:cases=[('V137',old),('V138',new)]
        if track:cases=[('V138',old),('V139',new)]
    for name,data in cases:
        z=np.c_[data['h'],data['z']]
        pred=ridge(z,targets,train)
        e=measure(pred,targets[~train])
        if name=='V128':
            np.testing.assert_allclose(e.mean(0),read(OUT/'summary.json')['latent']['all']['mean'],atol=1e-7)
        if name=='V132' and sequence:
            np.testing.assert_allclose(e.mean(0),read(OUT.parent/'mt132/validation.json')['V132']['all']['mean'],atol=1.e-7)
        if name=='V133' and timing:
            np.testing.assert_allclose(e.mean(0),read(OUT.parent/'mt133/validation.json')['V133']['all']['mean'],atol=1.e-7)
        if name=='V134' and choice:
            np.testing.assert_allclose(e.mean(0),read(OUT.parent/'mt134/validation.json')['V134']['all']['mean'],atol=1.e-7)
        if name=='V135' and scratch:
            np.testing.assert_allclose(e.mean(0),read(OUT.parent/'mt135/validation.json')['V135']['all']['mean'],atol=1.e-7)
        if name=='V137' and joint:
            np.testing.assert_allclose(e.mean(0),read(OUT.parent/'mt137/validation.json')['V137']['all']['mean'],atol=1.e-7)
        if name=='V138' and track:
            np.testing.assert_allclose(e.mean(0),read(OUT.parent/'mt138/validation.json')['V138']['all']['mean'],atol=1.e-7)
        agree=(data['act'][~train,6]==u[~train,6])
        result=dict(motion=float(np.abs(data['act'][~train,:3]-u[~train,:3]).mean()),
                    rotation=float(np.abs(data['act'][~train,3:6]-u[~train,3:6]).mean()))
        if scratch or joint or track:
            truth=targets[~train,:3]*1000
            forecast=pred[:,:3]*1000
            result['axis_mae_mm']=np.abs(forecast-truth).mean(0).tolist()
            with (RESULT/f'{name}-xyz.csv').open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.writer(f)
                w.writerow('id tick x_mm y_mm z_mm estimate_x_mm estimate_y_mm estimate_z_mm error_mm'.split())
                w.writerows([int(key),int(t),*xyz,*estimate,float(d)] for key,t,xyz,estimate,d
                            in zip(ids,tick,truth,forecast,e[:,0],strict=True))
        for title,mask in [('all',tick>=0),('first',tick==0),('close',close==1),('last',remaining<=20)]:
            x=e[mask]
            result[title]=dict(n=int(mask.sum()),mean=x.mean(0).tolist(),p90=np.percentile(x,90,axis=0).tolist(),
                               agree=int(agree[mask].sum()))
        # Refit each horizon excluding targets at and beyond first bilateral contact.
        clean=[]
        for j,ms in enumerate((20,40,60),1):
            keep=m[:,2]>ms
            val=keep&~train
            est=ridge(z[keep],targets[keep],train[keep])
            a=measure(est,targets[val])[:,[j,j+4]]
            clean.append(dict(ms=ms,n=len(a),xyz=float(a[:,0].mean()),axis=float(a[:,1].mean())))
        result['air']=clean
        for i,v in enumerate(e):
            rows.append([name,ids[i],tick[i],remaining[i],close[i],int(agree[i]),*v])
        print(name,'mean',e.mean(0).round(3),'close',result['close']['agree'],'air',clean,flush=True)
        report[name]=result
    with (RESULT/'validation.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow('model id tick ms_to_catch expert_close grip_agree xyz0 xyz20 xyz40 xyz60 axis0 axis20 axis40 axis60 speed radial'.split())
        w.writerows(rows)
    report['weights']=info['weights']
    (RESULT/'validation.json').write_text(json.dumps(report,allow_nan=False,indent=2),encoding='utf8')
if __name__=='__main__':
    import sys
    evaluate('--sequence' in sys.argv,'--timing' in sys.argv,'--choice' in sys.argv,'--scratch' in sys.argv,'--joint' in sys.argv,'--track' in sys.argv)
