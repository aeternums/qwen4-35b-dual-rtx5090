import concurrent.futures as futures
import json
import random
import sys
import threading
import time
import urllib.request

base=sys.argv[1].rstrip('/')
def one(payload, barrier=None):
    request=urllib.request.Request(base+'/generate',json.dumps(payload).encode(),{'Content-Type':'application/json'})
    if barrier: barrier.wait()
    start=time.monotonic()
    first=last=None
    initial=0
    with urllib.request.urlopen(request,timeout=150) as response:
        for line in response:
            if not line.startswith(b'data: '): continue
            raw=line[6:].strip()
            if raw==b'[DONE]': break
            data=json.loads(raw)
            meta=data['meta_info']
            n=meta['completion_tokens']
            if n:
                last=time.monotonic()
                if first is None: first,initial=last,n
    assert first is not None and n==payload['sampling_params']['max_new_tokens'],meta
    return dict(input=meta['prompt_tokens'],output=n,ttft=first-start,seconds=last-start,
                decode_tps=(n-initial)/(last-first) if last>first else None,
                accept=meta.get('spec_accept_length'),cached=meta.get('cached_tokens'))
def batch(phase,kind,length,output,c,seed):
    kwargs=dict(temperature=0,max_new_tokens=output,ignore_eos=True)
    payloads=[]
    for i in range(c):
        rng=random.Random(seed*20+i)
        if kind=='随机token':
            inp={'input_ids':rng.choices(range(1000,30000),k=length)}
        else:
            if kind=='代码':
                context='\n'.join(f'def handler_{j}(key: str) -> int:\n    return len(key) + {rng.randrange(2000)}\n' for j in range(length))
                instruction='用 Python 实现线程安全的有界 TTL LRU 缓存，给出完整代码、错误处理和测试，参考上面项目的代码风格。'
            else:
                context='\n'.join(f'记录 {j}：采样点 {rng.randrange(2000)} 记录到延迟 {rng.randrange(1000)} 毫秒。已按采样日期更新分类和备注。' for j in range(length))
                instruction='按指标分类归纳这批运行记录，写一份结构清晰的中文复盘，涵盖异常排查和验证步骤。'
            inp={'text':context+'\n\n'+instruction+'\n'}
        payloads.append(dict(**inp,sampling_params=kwargs,stream=True))
    barrier=threading.Barrier(c)
    started=time.monotonic()
    with futures.ThreadPoolExecutor(c) as pool: rows=list(pool.map(lambda x:one(x,barrier),payloads))
    elapsed=time.monotonic()-started
    if kind=='随机token': assert all(x['input']==length for x in rows)
    print(json.dumps(dict(phase=phase,kind=kind,length=length,output=output,c=c,seed=seed,seconds=elapsed,
        input_tps=sum(x['input'] for x in rows)/elapsed,output_tps=sum(x['output'] for x in rows)/elapsed,requests=rows),ensure_ascii=False),flush=True)
def text_prefill():
    for kind in ('代码','中文复盘'):
        for n in (8,240):
            for c in (1,4):
                for i in range(3):
                    batch('prefill',kind,n,1,c,51000+(kind=='代码')*10000+n*10+c*10+i)

if '--prefill-text-only' in sys.argv:
    text_prefill()
    raise SystemExit

batch('warmup','随机token',1024,32,1,100)
for n in (1024,8192,65536,261120):
    for c in ((1,4) if n<261120 else (1,)):
        for i in range(3 if n<261120 else 1):batch('prefill','随机token',n,1,c,1000+n*10+c*10+i)
for n,out in ((1024,128),(1024,1024),(8192,128),(8192,1024),(65536,128),(65536,1024),(261120,32)):
    for c in ((1,4) if n<261120 else (1,)):
        for i in range(3 if n<65536 else 1):batch('decode','随机token',n,out,c,2000+n*10+out*10+c*10+i)
for kind in ('代码','中文复盘'):
    for n,out in ((8,128),(8,768),(240,768)):
        for c in (1,4):
            for i in range(3):batch('decode',kind,n,out,c,3000+(kind=='代码')*10000+n*10+out*10+c*10+i)

text_prefill()
