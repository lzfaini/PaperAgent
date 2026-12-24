"""Local-only dense children. Cache is bound to model digest and the exact parent texts."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.request
import numpy as np

MODEL="qwen3-embedding:0.6b"
ROOT=Path(__file__).resolve().parents[1]/"benchmarks"/"adaptive"


def local(path,payload=None):
    url="http://127.0.0.1:11434/api/"+path
    data=json.dumps(payload).encode() if payload else None
    if os.getenv("PAPERAGENT_WINDOWS_OLLAMA")=="1":
        cmd=["/mnt/c/Windows/System32/curl.exe","-q","--noproxy","*","-fsS","--max-time","30"]
        if data:
            cmd+=["-H","Content-Type: application/json","--data-binary","@-"]
        return json.loads(subprocess.run(cmd+[url],input=data,check=True,capture_output=True,timeout=32).stdout)
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url,data,timeout=60) as res:
        return json.load(res)


def embed(texts):
    arr=np.asarray(local("embed",dict(model=MODEL,input=texts,truncate=False))["embeddings"],dtype=np.float32)
    if arr.ndim!=2 or len(arr)!=len(texts) or not np.isfinite(arr).all():
        raise ValueError("invalid child embedding")
    return arr/np.maximum(np.linalg.norm(arr,axis=1,keepdims=True),1e-9)


def windows(chunks):
    for cid in sorted(chunks):
        text=chunks[cid]["text"]
        for start in range(0,len(text),300):
            yield cid,text[start:start+400]
            if start+400>=len(text):
                break


def location(pairs):
    digest=next((m["digest"] for m in local("tags")["models"] if m["name"]==MODEL),None)
    if not digest:
        raise ValueError("missing local embedding model")
    fingerprint=hashlib.sha256(json.dumps([digest,pairs]).encode()).hexdigest()
    return ROOT/fingerprint


def build():
    chunks={c["chunk_id"]:c for c in map(json.loads,Path("corpus/chunks.jsonl").read_text(encoding="utf8").splitlines())}
    pairs=list(windows(chunks))
    folder=location(pairs)
    folder.mkdir(parents=True,exist_ok=True)
    blocks=[]
    for i in range(0,len(pairs),32):
        file=folder/f"{i}.npy"
        if not file.exists():
            batch=embed([text for _,text in pairs[i:i+32]])
            tmp=file.with_suffix(".tmp.npy")
            np.save(tmp,batch)
            tmp.replace(file)
        blocks.append(np.load(file))
        if i%640==0:
            print(i,len(pairs),flush=True)
    np.save(folder/"ready.npy",np.concatenate(blocks))
    (folder/"ready.npy").replace(folder/"vectors.npy")


class DenseChildren:
    def __init__(self,chunks):
        pairs=list(windows(chunks))
        self.parents=[cid for cid,_ in pairs]
        self.vectors=np.load(location(pairs)/"vectors.npy",mmap_mode="r")
        if len(self.vectors)!=len(pairs):
            raise ValueError("child count mismatch")

    def rank(self,query,allowed,k):
        scores=self.vectors @ embed([query])[0]
        result={}
        for i in np.argsort(-scores,kind="stable"):
            cid=self.parents[i]
            if allowed(cid):
                result[cid]=None
            if len(result)>=k:
                break
        return list(result)


if __name__=="__main__":
    build()
