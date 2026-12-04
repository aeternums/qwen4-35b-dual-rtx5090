import json,random,statistics,sys,time,urllib.request
base=sys.argv[1]
def req(ids,n,tag,out=1024):
    payload={'input_ids':ids,'sampling_params':{'max_new_tokens':out,'temperature':0,'ignore_eos':True},'stream':True}
    request=urllib.request.Request(base+'/generate',json.dumps(payload).encode(),{'Content-Type':'application/json'})
    start=time.monotonic()
    first=last=None
    meta={}
    first_count=0
    with urllib.request.urlopen(request,timeout=180) as response:
        for line in response:
            if not line.startswith(b'data: '): continue
            data=line[6:].strip()
            if data==b'[DONE]': break
            record=json.loads(data)
            meta=record['meta_info']
            count=meta['completion_tokens']
            if count:
                last=time.monotonic()
                if first is None:
                    first=last
                    first_count=count
    assert first is not None and meta['prompt_tokens']==n and meta['completion_tokens']==out,meta
    info=dict(case=tag,input=n,output=out,ttft=round(first-start,4),seconds=round(last-start,4),
              decode_tps=round((out-first_count)/max(last-first,0.000001),2),e2e_tps=round(out/(last-start),2),
              cached=meta.get('cached_tokens'),spec={k:v for k,v in meta.items() if 'spec' in k or 'accept' in k})
    print(json.dumps(info),flush=True)
    return info
def tokens(seed,count):
    return random.Random(seed).choices(range(1000,30000),k=count)
req(tokens(99,8192),8192,'warmup',128)
rows=[req(tokens(seed,8192),8192,f'8k-{seed}') for seed in (42,43,44)]
print(json.dumps({'median_8k':{k:statistics.median(x[k] for x in rows) for k in ('ttft','seconds','decode_tps','e2e_tps')}}),flush=True)
long=tokens(45,261120)
req(long[:65536],65536,'64k-cold',256)
req(long[:65536]+tokens(46,1024),66560,'64k-prefix',256)
req(tokens(47,261120),261120,'256k-cold',32)
