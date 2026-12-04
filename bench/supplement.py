import concurrent.futures as cf
import json
import random
import time
import sys
import urllib.request

BASE=sys.argv[1].rstrip('/')
def stream(path,payload):
    req=urllib.request.Request(BASE+path,json.dumps(payload).encode(),{'Content-Type':'application/json'})
    start=time.monotonic()
    first=last=None
    output=initial=0
    meta={}
    with urllib.request.urlopen(req,timeout=90) as response:
        for line in response:
            if not line.startswith(b'data: '):continue
            data=line[6:].strip()
            if data==b'[DONE]':break
            x=json.loads(data)
            if 'meta_info' in x:
                meta=x['meta_info']
                output=meta['completion_tokens']
                if output:
                    last=time.monotonic()
                    if first is None:first,initial=last,output
            else:
                if x.get('usage'):output=x['usage']['completion_tokens']
                choices=x.get('choices') or []
                if choices and choices[0]['delta'].get('content'):
                    last=time.monotonic()
                    if first is None:first=last
    assert first and output
    return dict(output=output,ttft=round(first-start,4),seconds=round(last-start,4),
                decode_tps=round((output-initial)/max(last-first,0.00001),2),accept=meta.get('spec_accept_length'))

def synthetic(seed):
    ids=random.Random(seed).choices(range(1000,30000),k=8192)
    res=stream('/generate',{'input_ids':ids,'sampling_params':{'temperature':0,'ignore_eos':True,'max_new_tokens':1024},'stream':True})
    assert res['output']==1024
    return res

for seeds in (range(801,805),range(805,809),range(809,813)):
    start=time.monotonic()
    with cf.ThreadPoolExecutor(4) as ex: rows=list(ex.map(synthetic,seeds))
    elapsed=time.monotonic()-start
    print(json.dumps(dict(case='mtp-on-c4',seeds=list(seeds),seconds=round(elapsed,4),aggregate_tps=round(4096/elapsed,2),requests=rows)),flush=True)
for task in (
    '用 Python 3.12 实现一个线程安全的有界 TTL LRU 缓存，给出关键边界条件说明和 unittest，输出完整代码。',
    '用 TypeScript 实现支持取消与指数退避的批量异步任务调度器，包含错误传播和并发上限的测试。直接给代码。',
    '用 Python 为离线 CSV 导入实现流式去重、字段验证、错误统计和 dry-run；给出完整 CLI 程序以及两个测试。'
):
    result=stream('/v1/chat/completions',dict(model='Qwen4-35B',messages=[dict(role='user',content=task)],
         reasoning_effort='none',temperature=0,max_tokens=768,stream=True,stream_options={'include_usage':True}))
    print(json.dumps(dict(case='mtp-on-code-c1',task=task,**result),ensure_ascii=False),flush=True)
