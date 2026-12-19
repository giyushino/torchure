# ruff: noqa  (archived experiment script, kept as run; only this line was added)
import csv
import ctypes
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'small'))
from study import OLD, DATA, plans

sys.path.insert(0,str(ROOT/'large'))
from run_large import schedule, R, S, N

lib=ctypes.CDLL(str(ROOT/'grams.so'))
lib.overlap.argtypes=[np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS') for t in (np.uint16,np.int32,np.int64)]+[ctypes.c_int]*4+[np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')]


def measure(size,seed):
    large=size=='large'
    if large:
        pool=np.load(DATA/'web.npy')
        width=S
        orders={m:schedule(m,seed) for m in ('original','within','global','rolling')}
    else:
        pool=np.fromfile(next((OLD.parent/'cache').glob('*.bin')),dtype=np.uint32)
        width=512
        orders=plans(seed)
    assert pool.max()<32768
    ends=np.flatnonzero(pool==2)+1
    docs=np.split(pool,ends)
    lengths=np.array(list(map(len,docs)))
    rows=(len(pool)+width-1)//width
    data=np.zeros((8,rows*width),dtype=np.uint16)
    docids=np.full_like(data,-1,dtype=np.int32)
    for e in range(8):
        if large:
            order=np.random.default_rng(seed+e).permutation(len(ends))
        else:
            order=np.r_[np.random.default_rng([42 if seed==67 else seed,e]).permutation(len(ends)),len(ends)]
        data[e,:len(pool)]=np.concatenate([docs[i] for i in order])
        docids[e,:len(pool)]=np.repeat(order,lengths[order])
    data=data.reshape(-1,width)
    docids=docids.reshape(-1,width)
    if not large:
        assert np.array_equal(data,np.load(OLD/f'replay-{seed}.npz')['rows'])
    else:
        from starved.run import windows
        for e in (0,7):
            _,y=windows(pool,seed+e)
            assert np.array_equal(data[e*R:(e+1)*R].ravel()[:N],y.numpy().ravel()[:N])
    valid=np.full(8*rows,width,dtype=np.int32)
    valid[rows-1::rows]=len(pool)-(rows-1)*width
    # Run-length encode document spans before counting per-batch contributions.
    flat=docids.ravel()
    starts=np.concatenate([i*width+np.r_[0,np.flatnonzero(row[1:]!=row[:-1])+1]
                           for i,row in enumerate(docids)])
    sizes=np.diff(np.r_[starts,len(flat)])
    byrow=np.split(np.arange(len(starts)),np.flatnonzero(starts%width==0)[1:])
    keys=flat[starts]
    for mode,idx in orders.items():
        dest=ROOT/size/f'batches-{seed}-{mode}.csv'
        if dest.exists():
            continue
        idx=idx.ravel().astype(np.int64)
        hist=np.empty((len(idx)//16,2))
        assert lib.overlap(data,valid,idx,width,len(hist),round(rows/32),27 if large else 22,hist)==0
        if not large and mode in ('original','epoch'):
            ref=np.load(OLD/f'overlap-replay-{seed}.npy')
            np.testing.assert_allclose(hist[:,0],ref[0 if mode=='original' else -1,:,0])
        tmp=dest.with_suffix('.tmp')
        with tmp.open('w') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(['step','valid_positions','docs','max_doc_share','effective_docs','recent_64','recent_half_pass'])
            for t,batch in enumerate(idx.reshape(-1,16)):
                parts=np.concatenate([byrow[i] for i in batch])
                parts=parts[keys[parts]>=0]
                shares=np.bincount(keys[parts],weights=sizes[parts])
                n=valid[batch].sum()
                assert shares.sum()==n
                shares=shares[shares>0]/n
                w.writerow([t+1,n,len(shares),shares.max(),1/(shares@shares),*hist[t]])
        np.save(dest.with_suffix('.npy'),idx)
        tmp.replace(dest)
        print(time.ctime(),dest.name,hashlib.sha256(idx).hexdigest(),flush=True)


if __name__=='__main__':
    for s in (67,68,69):
        measure('small',s)
    for s in (42,43,44):
        measure('large',s)
