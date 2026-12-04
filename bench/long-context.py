import concurrent.futures as cf
import json
import random
import sys
import threading
import time
import urllib.request

base=sys.argv[1].rstrip('/')
def run(count, output, seed, barrier):
    tokens=random.Random(seed).choices(range(1000,30000),k=count)
    payload={'input_ids':tokens,'stream':True,'sampling_params':{
        'max_new_tokens':output,'ignore_eos':True,'temperature':0}}
    request=urllib.request.Request(base+'/generate',json.dumps(payload).encode(),{'Content-Type':'application/json'})
    barrier.wait(timeout=60)
    start=time.monotonic()
    first=last=None
    first_count=0
    meta={}
    size=0
    with urllib.request.urlopen(request,timeout=900) as response:
        for line in response:
            if not line.startswith(b'data: '): continue
            raw=line[6:].strip()
            if raw==b'[DONE]': break
            item=json.loads(raw)
            if 'error' in item: raise RuntimeError(item['error'])
            meta=item['meta_info']
            size=meta['completion_tokens']
            if not size: continue
            last=time.monotonic()
            if first is None: first,first_count=last,size
    assert first is not None and meta['prompt_tokens']==count and size==output,meta
    assert meta.get('cached_tokens',0)==0,meta
    return {'input':count,'output':size,'ttft':first-start,'seconds':last-start,
        'prefill_input_over_ttft':count/(first-start),
        'decode_tps':(size-first_count)/(last-first) if last>first else None,
        'accept_length':meta.get('spec_accept_length'),'cached_tokens':meta.get('cached_tokens',0),
        'start':start,'first':first,'last':last}
def batch(label,count,output,c,seed):
    print(f'Start {label} output={output} concurrency={c}',file=sys.stderr,flush=True)
    barrier=threading.Barrier(c)
    with cf.ThreadPoolExecutor(c) as pool:
        jobs=[pool.submit(run,count,output,seed+i,barrier) for i in range(c)]
        rows=[j.result() for j in jobs]
    duration=max(r['last'] for r in rows)-min(r['start'] for r in rows)
    both_decode_overlap=max(0,min(r['last'] for r in rows)-max(r['first'] for r in rows)) if c>1 else None
    out={'case':label,'input_per_request':count,'output_per_request':output,'concurrency':c,
         'seconds':duration,'batch_input_tps':count*c/duration if output==1 else None,
         'batch_output_tps':output*c/duration,'same_time_decode_seconds':both_decode_overlap,
         'requests':[{k:v for k,v in r.items() if k not in ('start','first','last')} for r in rows]}
    print(json.dumps(out),flush=True)
batch('warmup',8192,32,1,60)
for label,count,c,seed in [('512K',523264,1,301),('near-1M',1044480,1,401),('dual-near-1M',1044480,2,501)]:
    batch(label+'-prefill',count,1,c,seed)
    batch(label+'-decode',count,512,c,seed+10)
