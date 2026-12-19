import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from starved import run as base

ROOT = Path(__file__).resolve().parent
base.ROOT = Path('/home/allanz/torchure-transfer/starved/out')
S = base.SEQ
N = 50_000_000
R = math.ceil(N/S)
STEPS = math.ceil(R/base.BATCH)
TOTAL = STEPS*8


def schedule(mode, seed):
    rng = np.random.default_rng([seed, 777])
    ix = np.arange(8*R)
    if mode == 'within':
        for part in ix.reshape(8,R):
            rng.shuffle(part)
    elif mode == 'global':
        rng.shuffle(ix)
    elif mode == 'rolling':
        k = round(R/8)
        buf = ix[:k].copy()
        for i, slot in enumerate(rng.integers(k,size=len(ix)-k)):
            ix[i], buf[slot] = buf[slot], i+k
        ix[-k:] = rng.permutation(buf)
    else:
        assert mode == 'original'
    assert np.array_equal(np.sort(ix),np.arange(8*R))
    if mode in ('within','original'):
        assert np.array_equal(np.sort(ix.reshape(8,R),axis=1).ravel(),np.arange(8*R))
    return ix


def store(path, value):
    tmp = path.with_suffix('.tmp')
    torch.save(value,tmp)
    tmp.replace(path)


def train(seed, mode):
    folder = ROOT/f'{seed}-{mode}'
    folder.mkdir(exist_ok=True)
    if (folder/'result.json').exists():
        return
    started = time.time()
    torch.manual_seed(seed)
    with torch.device('cuda'):
        model = base.Llama3(num_layers=18,num_heads=16,num_kv_heads=16,
                            emb_dim=1024,ffn_dim=2816,vocab_size=32000,rope_base=10000)
        model.init_weights()
    assert sum(p.numel() for p in model.parameters()) == 296784896
    h=hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy())
    fingerprint=h.hexdigest()
    for block in model.blocks:
        block.compile(dynamic=False)
    opt = torch.optim.AdamW(model.parameters(),betas=(.9,.95),fused=True)
    data=np.load(base.ROOT/'web.npy')
    assert len(data)==N and data[-1]==2
    ix=schedule(mode,seed)
    np.save(folder/'order.npy',ix)
    x=torch.empty((8*R,S),device='cuda',dtype=torch.int32)
    y=torch.empty_like(x,dtype=torch.long)
    for e in range(8):
        a,b=base.windows(data,seed+e)
        x[e*R:(e+1)*R].copy_(a)
        y[e*R:(e+1)*R].copy_(b)
    counts=np.full(len(ix),S)
    counts[R-1::R]=N-(R-1)*S
    assert counts[ix].sum()==8*N
    dev=torch.tensor(np.load(base.ROOT/'dev.npy'),device='cuda',dtype=torch.long)
    v=dev.unfold(0,S+1,S)[::32]
    assert len(v)==8
    idx=torch.arange(0,R,R//8,device='cuda')[:8]
    tx,ty=x[idx],y[idx]
    cursor=0
    events=[]
    best=math.inf
    selected=0
    resume=folder/'resume.pt'
    if resume.exists():
        state=torch.load(resume,weights_only=True,map_location='cpu')
        assert state['init']==fingerprint
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        torch.cuda.set_rng_state(state['rng'])
        cursor,events,best,selected=state['done'],state['events'],state['best'],state['selected']
        del state
    print('START',seed,mode,fingerprint,cursor,time.ctime(),flush=True)
    t0=time.time()
    for e in range(cursor,8):
        split=np.array_split(ix[e*R:(e+1)*R],STEPS)
        for j,ids in enumerate(split):
            step=e*STEPS+j+1
            warm=round(.01*TOTAL)
            lr=.001*min(1,step/warm)*(1+math.cos(math.pi*max(0,step-warm)/(TOTAL-warm)))/2
            opt.param_groups[0].update(lr=lr,weight_decay=.1)
            opt.zero_grad(set_to_none=True)
            n=int(counts[ids].sum())
            value=0
            for i in range(0,len(ids),8):
                chunk=ids[i:i+8]
                idx=torch.as_tensor(chunk,device='cuda')
                obj=base.loss(model,x.index_select(0,idx),y.index_select(0,idx))*(int(counts[chunk].sum())/n)
                obj.backward()
                value+=obj.detach()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            row=dict(step=step,tokens=n,lr=lr,loss=value.item(),grad=norm.item())
            if step%32==0 or min(j,STEPS-1-j) in (0,15,16):
                with torch.no_grad():
                    row.update(train=base.loss(model,tx,ty).item(),dev=base.loss(model,v[:,:-1],v[:,1:]).item())
            events.append(row)
            if step%100==0 or step in (1,10,32) or j==STEPS-1:
                print(time.ctime(),step,round(row['loss'],4),'s/step',round((time.time()-t0)/(step-cursor*STEPS),3),flush=True)
        score=base.evaluate(model,'dev')
        row['full_dev']=score
        if score<best:
            best,selected=score,e+1
            store(folder/'best.pt',model.state_dict())
        print('EPOCH',e+1,score,flush=True)
        (folder/'events.json').write_text(json.dumps(events,allow_nan=False))
        store(resume,dict(init=fingerprint,model=model.state_dict(),opt=opt.state_dict(),
                          done=e+1,events=events,best=best,selected=selected,rng=torch.cuda.get_rng_state()))
    assert sum(r['tokens'] for r in events)==8*N
    final=base.evaluate(model,'test')
    model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True))
    result=dict(seed=seed,mode=mode,init=fingerprint,dev=best,selected=selected,
                best_test=base.evaluate(model,'test'),final_test=final,half_dev=events[4*STEPS-1]['full_dev'],
                clip_fraction=float(np.mean([r['grad']>1 for r in events])),seconds=time.time()-started)
    tmp=folder/'result.tmp'
    tmp.write_text(json.dumps(result,allow_nan=False))
    tmp.replace(folder/'result.json')
    print('DONE',result,flush=True)


if __name__=='__main__':
    train(int(sys.argv[1]),sys.argv[2])
