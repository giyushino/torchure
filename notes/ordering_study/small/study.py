# ruff: noqa  (archived experiment script, kept as run; only this line was added)
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from torchure.core.grad_helper import clip_grad_norm
from torchure.models.llama3.llama3 import Llama3
from torchure.objectives.autoregressive import ARObjective
from torchure.optimizer.builder import build_optimizer, build_scheduler

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parents[1]/'loss-smoke-66220d7'/'replicas'
DATA=Path('/home/allanz/torchure-transfer/starved/out')
DELAYS=(0,1,2,4,8,16,32,64,128)
CUTS=(256,512,896)
SEEDS=(67,68,69)


def write(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(path)


def plans(seed):
    # Preserve the prior PyTorch within-pass permutation for the clipping baseline.
    g=torch.Generator().manual_seed(42 if seed==67 else seed)
    lo=np.arange(16384).reshape(1024,16)
    hi=torch.cat([x for chunk in torch.arange(16384).split(2048)
                  for x in torch.utils.data.DataLoader(chunk,batch_size=16,shuffle=True,generator=g)]).numpy().reshape(-1,16)
    rng=np.random.default_rng([seed,121])
    within=np.concatenate([rng.permutation(chunk) for chunk in np.arange(1024).reshape(8,128)])
    across=rng.permutation(1024)
    orders={'original':lo,'epoch':hi,'A':lo[within],'B':lo[across],'C':hi[within],'D':hi[across]}
    for name,a in orders.items():
        assert np.array_equal(np.sort(a.ravel()),lo.ravel())
        if name not in ('B','D'):
            assert np.array_equal(a//2048,lo//2048)
    for a,b,base in [('A','B',lo),('C','D',hi)]:
        assert np.array_equal(orders[a][within.argsort()],base)
        assert np.array_equal(orders[b][across.argsort()],base)
    return orders


def passages():
    # Interventions come from a separate document pool, not the 1M-token training stream.
    data=np.load(DATA/'web.npy')
    chunks=np.split(data,np.flatnonzero(data==2)[:-1]+1)
    pool=np.fromfile(next((OLD.parent/'cache').glob('*.bin')),dtype=np.uint32)
    prefixes={doc[:64].astype(np.uint16).tobytes() for doc in np.split(pool,np.flatnonzero(pool==2)+1)}
    rng=np.random.default_rng(942)
    pairs=[]
    for i in rng.permutation(len(chunks)):
        doc=chunks[i]
        key=doc[:64].astype(np.uint16).tobytes()
        if len(doc)<1025 or key in prefixes:
            continue
        prefixes.add(key)
        j=int(rng.integers(len(doc)-1024))
        pairs.append(doc[j:j+1024].reshape(2,512))
        if len(pairs)==512:
            break
    pairs=np.array(pairs).reshape(32,16,2,512)
    # The random-document arm reuses the same intervention texts, paired to different targets.
    assert len(set(x.tobytes() for x in pairs.reshape(-1,512)))==1024
    return pairs


class Trial:
    def __init__(self,seed,device='cuda'):
        cfg=json.loads(next((OLD/f'replay-{seed}-original').glob('attempts/*/manifest.json')).read_text())['config']
        torch.manual_seed(seed)
        self.model=Llama3(**cfg['model']['config']).to(device)
        self.model.init_weights()
        self.init=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in self.model.parameters())).hexdigest()
        torch.manual_seed(seed+1)
        self.opt=build_optimizer(self.model,'adamw',cfg['optimizer']['config'])
        self.sched=build_scheduler(self.opt,cfg['optimizer']['scheduler'])
        self.objective=ARObjective(**cfg['objective']['config'])

    def update(self,x,clip=1.):
        with torch.autocast('cuda',torch.bfloat16):
            loss=self.objective.compute_loss(self.model,dict(input_ids=x,labels=x))
        loss.backward()
        norm=clip_grad_norm(self.model.parameters(),None,clip)
        self.opt.step()
        self.opt.zero_grad()
        self.sched.step()
        return torch.stack([loss.detach(),norm])

    @torch.no_grad()
    def score(self,b):
        self.model.eval()
        with torch.autocast('cuda',torch.bfloat16):
            loss=F.cross_entropy(self.model(b[:,:-1]).flatten(0,1),b[:,1:].flatten(),reduction='none')
        self.model.train()
        return loss.view(len(b),-1).mean(1)

    def state(self):
        return dict(model=self.model.state_dict(),opt=self.opt.state_dict(),sched=self.sched.state_dict(),
                    cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())

    def restore(self,state):
        self.model.load_state_dict(state['model'])
        self.opt.load_state_dict(copy.deepcopy(state['opt']))
        self.sched.load_state_dict(copy.deepcopy(state['sched']))
        torch.set_rng_state(state['cpu'])
        torch.cuda.set_rng_state(state['cuda'])


def checkpoint(step):
    return ROOT/f'branch-{step}.pt'


def run(seed,name,ids,rows,held,clip):
    path=ROOT/f'{seed}-{name}-{clip}.json'
    if path.exists():
        return
    trial=Trial(seed)
    stream=rows[torch.as_tensor(ids,device='cuda')]
    metrics=[]
    probes=[]
    start=time.time()
    for step,x in enumerate(stream,1):
        metrics.append(trial.update(x,clip))
        if step%16==0:
            probes.append(torch.stack([trial.score(rows[::512]).mean(),trial.score(held[::16]).mean()]))
        if seed==67 and name=='original' and clip==1 and step in CUTS:
            tmp=checkpoint(step).with_suffix('.tmp')
            torch.save(trial.state(),tmp)
            tmp.replace(checkpoint(step))
    trace=torch.stack(metrics).cpu().numpy()
    fixed=torch.stack(probes).cpu().numpy()
    final=torch.cat([trial.score(b) for b in held.split(16)]).mean().item()
    print(time.ctime(),path.name,'held',final,'sec',time.time()-start,flush=True)
    write(path,dict(seed=seed,name=name,clip=clip,init=trial.init,held=final,trace=trace.tolist(),fixed=fixed.tolist(),
                    over_one=float((trace[:,1]>1).mean()),clipped=float((trace[:,1]>clip).mean()) if clip else 0.))


def exposure(rows,ids):
    trial=Trial(67)
    batches=rows[torch.as_tensor(ids,device='cuda')]
    pairs=torch.as_tensor(passages().astype(np.int64),device='cuda')
    for cut in CUTS:
        state=torch.load(checkpoint(cut),weights_only=True)
        filler=batches[cut:cut+128]
        # Test restored optimizer continuity against the actual unbranched trajectory.
        ref=json.loads((ROOT/'67-original-1.0.json').read_text())['trace'][cut]
        for _ in range(2):
            trial.restore(state)
            np.testing.assert_allclose(trial.update(filler[0]).cpu().numpy(),ref,rtol=1e-4,atol=1e-5)
        for i,(a,b) in enumerate(zip(pairs[:,:,0],pairs[:,:,1])):
            path=ROOT/f'exposure-{cut}-{i}.json'
            if path.exists():
                continue
            scores={}
            for arm,x in [('related',a),('random',pairs[(i+1)%len(pairs),:,0]),('exact',b)]:
                trial.restore(state)
                baseline=trial.score(b)
                if arm=='related':
                    before=baseline
                else:
                    torch.testing.assert_close(baseline,before)
                trial.update(x)
                losses=[trial.score(b)]
                for k,f in enumerate(filler,1):
                    trial.update(f)
                    if k in DELAYS:
                        losses.append(trial.score(b))
                scores[arm]=torch.stack(losses).tolist()
            write(path,dict(cut=cut,batch=i,before=before.tolist(),delays=DELAYS,scores=scores))
            if i%4==0:
                print(time.ctime(),'exposure',cut,i,flush=True)


def main():
    if '--check' in sys.argv:
        for seed in SEEDS:
            print(seed,plans(seed).keys())
        print(passages().shape,Trial(67,'cpu').init)
        return
    held=torch.as_tensor(np.load(DATA/'test.npy')[:512*512].reshape(512,512).astype(np.int64),device='cuda')
    for seed in SEEDS:
        rows=torch.as_tensor(np.load(OLD/f'replay-{seed}.npz')['rows'].astype(np.int64),device='cuda')
        orders=plans(seed)
        np.savez(ROOT/f'order-{seed}.npz',**orders)
        for name,ids in orders.items():
            run(seed,name,ids,rows,held,1.)
        for clip in (.5,2.,None):
            for name in ('original','epoch'):
                run(seed,name,orders[name],rows,held,clip)
        assert len({json.loads(p.read_text())['init'] for p in ROOT.glob(f'{seed}-*.json')})==1
    rows=torch.as_tensor(np.load(OLD/'replay-67.npz')['rows'].astype(np.int64),device='cuda')
    exposure(rows,plans(67)['original'])
    (ROOT/'complete').touch()


if __name__=='__main__':
    main()
