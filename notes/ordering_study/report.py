import csv
import json
import time
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parent
small=root/'small'
large=root/'large'


def dump(path,lines):
    tmp=path.with_suffix('.partial')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(path)


def table(lines,header,rows):
    lines.extend(['','| '+' | '.join(header)+' |','|'+'---|'*len(header)])
    for row in rows:
        lines.append('| '+' | '.join(f'{x:.5f}' if isinstance(x,float) else str(x) for x in row)+' |')
    lines.append('')


def read(p):
    return json.loads(p.read_text())


def batches(folder,seed,name):
    path=folder/f'batches-{seed}-{name}.csv'
    if not path.exists():
        return None
    actual=folder/f'{seed}-{name}'/'order.npy' if folder==large else folder/f'order-{seed}.npz'
    if actual.exists():
        arr=np.load(actual)
        ids=arr if folder==large else arr[name].ravel()
        np.testing.assert_array_equal(ids,np.load(path.with_suffix('.npy')))
    with path.open() as f:
        return list(csv.DictReader(f))


def report():
    progress=[len(list(large.glob('*-*/result.json'))),len(list(small.glob('6?-*.json'))),
              len(list(small.glob('exposure-*.json'))),len(list(root.glob('*/batches-*.csv')))]
    print(time.ctime(),progress,flush=True)
    lines=['# Ordering study',time.ctime(),'',
           'Completed: %d/12 large runs, %d/36 small runs, %d/96 exposure trials, %d/30 batch traces.'%tuple(progress)]
    for gpu in (2,3):
        lines.extend(['',f"GPU {gpu}: `{(root/f'worker-{gpu}.log').read_text().splitlines()[-1]}`"])
    if (root/'failures.txt').exists():
        lines.extend(['','Check worker logs for failed attempts:',(root/'failures.txt').read_text()])
    lines+=['','## 297M (full dev/test, nats/token)']
    results=[]
    effects={}
    for s in (42,43,44):
        init=set()
        for m in ('original','within','global','rolling'):
            path=large/f'{s}-{m}'
            b=batches(large,s,m)
            if not (path/'result.json').exists():
                continue
            r=read(path/'result.json')
            e=read(path/'events.json')
            assert len(e)==6104 and sum(x['tokens'] for x in e)==400_000_000
            if b:
                assert [int(x['valid_positions']) for x in b]==[x['tokens'] for x in e]
            init.add(r['init'])
            effects[s,m]=r
            results.append([s,m,r['half_dev'],r['dev'],r['selected'],r['best_test'],r['final_test'],r['clip_fraction']])
        assert len(init)<=1
    table(lines,['Seed','Order','Dev @4','Best dev','Epoch','Test @best dev','Test @8','Clipped'],results)
    lines+=['Paired differences (first minus second). Negative favors the first order.']
    contrasts=[]
    for a,b,key in [('within','original','half_dev'),('within','global','final_test'),('rolling','within','final_test')]:
        deltas=[effects[s,a][key]-effects[s,b][key] for s in (42,43,44) if (s,a) in effects and (s,b) in effects]
        if deltas:
            contrasts.append([a,b,key,len(deltas),float(np.mean(deltas)),', '.join(f'{x:+.5f}' for x in deltas)])
    table(lines,['First','Second','Metric','Pairs','Mean','Each paired delta'],contrasts)
    lines+=['## 13M (16K periodic validation; 262K final held-out)']
    results=[]
    paired={}
    for m in ['original','epoch','A','B','C','D']:
        for clip in (['1.0','0.5','2.0','None'] if m in ('original','epoch') else ['1.0']):
            records=[]
            for s in (67,68,69):
                path=small/f'{s}-{m}-{clip}.json'
                if not path.exists():
                    continue
                r=read(path)
                b=batches(small,s,m)
                assert len(r['fixed'])==64 and len(r['trace'])==1024
                records.append([r['fixed'][7][1],r['fixed'][31][1],r['held'],r['clipped'],
                                np.mean([float(x['docs']) for x in b]) if b else np.nan])
                paired[s,m,clip]=records[-1]
            if records:
                results.append([m,clip,len(records),*np.mean(records,axis=0).tolist()])
    table(lines,['Order','Clip','Seeds','Val @128','Val @512','Held @1024','Clipped','Docs/batch'],results)
    contrasts=[]
    for a,b in [('C','A'),('D','B'),('A','B'),('C','D'),('original','A'),('epoch','original')]:
        for c in (['1.0','0.5','2.0','None'] if a=='epoch' else ['1.0']):
            vals=[np.subtract(paired[s,a,c][:3],paired[s,b,c][:3]) for s in (67,68,69)
                  if (s,a,c) in paired and (s,b,c) in paired]
            if vals:
                contrasts.append([a,b,c,len(vals),*np.mean(vals,axis=0).tolist()])
    table(lines,['First','Second','Clip','Pairs','Delta @128','Delta @512','Delta held'],contrasts)
    lines+=['## Exposure: random minus intervention (positive = easier)','','One base seed. Same 32 target batches at each cut; these are not independent model replicas.']
    results=[]
    for cut in (256,512,896):
        trials=[read(p) for p in sorted(small.glob(f'exposure-{cut}-*.json'))]
        if not trials:
            continue
        a={k:np.array([t['scores'][k] for t in trials]).mean(axis=(0,2)) for k in ('random','related','exact')}
        for i,k in enumerate(trials[0]['delays']):
            results.append([cut,len(trials),k,float(a['random'][i]-a['related'][i]),float(a['random'][i]-a['exact'][i])])
    table(lines,['Cut','Batches','Delay','Same document','Exact'],results)
    dump(root/'RESULTS.md',lines)
    return progress==[12,36,96,30]


if __name__=='__main__':
    for _ in range(600):
        if report():
            break
        time.sleep(60)
