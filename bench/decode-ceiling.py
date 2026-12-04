import argparse
import bisect
import concurrent.futures as cf
import hashlib
import json
import statistics
import subprocess
import threading
import time
import urllib.request

from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('base')
parser.add_argument('--namespace',default=None)
parser.add_argument('--levels',nargs='+',type=int,default=[1,4,8,16])
parser.add_argument('--gpus',default='0,1')
args=parser.parse_args()
base=args.base.rstrip('/')
namespace=args.namespace or str(time.time_ns())
fixture=json.loads(Path(__file__).with_name('decode-fixture.json').read_text())

def gpu_temp():
    text=subprocess.check_output(['nvidia-smi','-i',args.gpus,'--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],text=True)
    return max(float(x.strip()) for x in text.splitlines())

def cool():
    for _ in range(90):
        if gpu_temp()<=70: return
        time.sleep(2)
    raise RuntimeError('GPU did not cool to 70°C')

def stream(prompt, limit, stop, barrier, firsts, index, duration=None):
    payload={'model':'Qwen4-35B','messages':[{'role':'user','content':prompt}],
        'reasoning_effort':'none','temperature':1,'top_p':1,'max_tokens':limit,
        'ignore_eos':bool(duration),'stream':True,
        'stream_options':{'include_usage':True,'continuous_usage_stats':True}}
    req=urllib.request.Request(base+'/v1/chat/completions',json.dumps(payload).encode(),{'Content-Type':'application/json'})
    if barrier: barrier.wait(timeout=15)
    started=time.monotonic()
    arrivals=[]
    last_usage={}
    with urllib.request.urlopen(req,timeout=90) as r:
        for line in r:
            if stop.is_set():raise RuntimeError('Thermal guard stopped batch')
            if not line.startswith(b'data: '):continue
            raw=line[6:].strip()
            if raw==b'[DONE]':break
            data=json.loads(raw)
            if 'error' in data:raise RuntimeError(data['error'])
            usage=data.get('usage')
            if not usage:continue
            last_usage=usage
            count=usage['completion_tokens']
            if not count or (arrivals and count==arrivals[-1][1]):continue
            now=time.monotonic()
            if not arrivals:firsts[index]=now
            arrivals.append((now,count))
            if duration and all(x is not None for x in firsts) and now>=max(firsts)+duration:
                break
    if not arrivals:raise RuntimeError(f'No continuous output usage: {last_usage}')
    return dict(arrivals=arrivals,ttft=arrivals[0][0]-started,prompt=last_usage['prompt_tokens'],output=arrivals[-1][1])

def prompt(kind, nonce, repeats):
    if kind=='code':
        return nonce+' '+('\n\n'.join([fixture['task']]*repeats))+'\n\n'+fixture['suffix']
    return nonce+' Write a long, detailed account of a group restoring a mountain observatory. Continue the story through many distinct scenes with dialogue, technical obstacles, and careful descriptions. Keep writing through the conclusion.'

def batch(kind,c,round_,repeats,duration=None):
    cool()
    lock=threading.Barrier(c)
    firsts=[None]*c
    stop=threading.Event()
    finished=threading.Event()
    temps=[]
    def monitor():
        while not finished.is_set():
            temps.append(gpu_temp())
            if temps[-1]>=85:stop.set()
            finished.wait(1)
    watcher=threading.Thread(target=monitor,daemon=True)
    watcher.start()
    started=time.monotonic()
    try:
        with cf.ThreadPoolExecutor(c) as pool:
            jobs=[]
            for i in range(c):
                nonce=hashlib.sha256(f'{namespace}:{kind}:{c}:{round_}:{i}'.encode()).hexdigest()[:16]
                jobs.append(pool.submit(stream,prompt(kind,nonce,repeats),32768 if duration else 2048,
                    stop,lock,firsts,i,duration))
            result=[j.result() for j in jobs]
    finally:
        finished.set()
        watcher.join()
    a=max(x['arrivals'][0][0] for x in result)
    b=min(x['arrivals'][-1][0] for x in result)
    if duration:b=min(b,a+duration)
    gaps=[y[0]-x[0] for r in result for x,y in zip(r['arrivals'],r['arrivals'][1:]) if a<=x[0]<y[0]<=b]
    edge=statistics.median(gaps)/2 if gaps and not duration else 0
    def count_at(points,stamp):
        i=bisect.bisect_right(points,(stamp,float('inf')))-1
        return points[i][1] if i>=0 else 0
    seconds=max(b-a,0)
    in_window=[]
    for r in result:
        points=r.pop('arrivals')
        r['decode_tps']=(points[-1][1]-points[0][1])/(points[-1][0]-points[0][0]) if len(points)>1 else 0
        in_window.append(count_at(points,b+edge)-count_at(points,a+edge) if seconds else 0)
    record=dict(kind=kind,c=c,round=round_,window_seconds=seconds,window_tokens=sum(in_window),
        window_tps=sum(in_window)/seconds if seconds else None,peak_c=max(temps),requests=result,
        duration=time.monotonic()-started,window_per_stream=in_window)
    print(json.dumps(record),flush=True)

cal=stream(prompt('code','calibration',5),1,threading.Event(),None,[None],0)
repeats=max(1,round(5*2150/cal['prompt']))
for c in args.levels:
    for i in range(5):batch('code',c,i,repeats)
for c in args.levels:
    for i in range(2):batch('text',c,i,repeats,30)
