"""Serial web worker: bounded read retries and resumable local research turns."""
import hashlib
import json
import random
import time
import httpx


class Paused(RuntimeError):
    pass


def transient(exc):
    code=getattr(exc,"status_code",None)
    if code is not None:
        return code in (408,429,500,502,503,504)
    return isinstance(exc,(TimeoutError,ConnectionError,httpx.TransportError)) or type(exc).__name__ in {
        "APIConnectionError","APITimeoutError","RemoteProtocolError"}


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,default=str).encode()).hexdigest()


class Breakers:
    """Shared across turns in one single-worker Workspace."""
    def __init__(self,clock=time.monotonic):
        self.clock=clock
        self.state={}

    def check(self,key):
        _,until=self.state.get(key,(0,0))
        if until>self.clock():
            raise Paused("服务暂时熔断，请稍后再试")

    def failure(self,key,delay=0):
        count=self.state.get(key,(0,0))[0]+1
        self.state[key]=(count,self.clock()+max(delay,30 if count>=3 else 0))

    def success(self,key):
        self.state.pop(key,None)


class Checkpoint:
    """One job per session. Chain prompt/argument hashes so changed inputs invalidate downstream results."""
    def __init__(self,store,session,identity):
        self.store,self.session=store,session
        self.chain=digest(identity)
        self.position=0
        with store.connect() as db:
            db.execute("DELETE FROM qa_steps WHERE expires<=?",(time.time(),))

    def read(self,stage,inputs):
        self.position+=1
        self.chain=digest([self.chain,stage,inputs])
        with self.store.connect() as db:
            row=db.execute("SELECT body FROM qa_steps WHERE session_id=? AND step=? AND fingerprint=? AND expires>?",
                           (self.session,self.position,self.chain,time.time())).fetchone()
            if row is None:
                db.execute("DELETE FROM qa_steps WHERE session_id=? AND step>=?",(self.session,self.position))
                return None
            return json.loads(row[0])

    def save(self,result):
        with self.store.connect() as db:
            db.execute("INSERT OR REPLACE INTO qa_steps VALUES (?,?,?,?,?)",
                       (self.session,self.position,self.chain,json.dumps(result,ensure_ascii=False),time.time()+3600))


class Harness:
    def __init__(self,breakers,checkpoint=None,*,clock=time.monotonic,sleep=time.sleep,
                 seconds=180,tokens=50000,retries=2):
        self.breakers,self.checkpoint=breakers,checkpoint
        self.clock,self.sleep=clock,sleep
        self.deadline=clock()+seconds
        self.remaining,self.retries=tokens,retries
        self.retry_count=0
        self.failure=None
        self.hits=0
        self.attempts=0
        self.tools=[]

    def check(self,estimate=0):
        if self.failure:
            raise self.failure
        if self.clock()>=self.deadline or estimate>self.remaining or self.attempts>=24:
            self.failure=Paused("本轮已达到时间、调用次数或 Token 预算")
            raise self.failure

    def perform(self,key,stage,inputs,fn,estimate=0):
        self.check()
        if self.checkpoint:
            saved=self.checkpoint.read(stage,inputs)
            if saved is not None:
                self.hits+=1
                return saved,True
        for attempt in (1,2):
            self.check(estimate)
            try:
                self.breakers.check(key)
            except Paused as exc:
                self.failure=exc
                raise
            self.attempts+=1
            try:
                result=fn(attempt)
            except Exception as exc:
                if not transient(exc):
                    if key.startswith("model:"):
                        self.failure=Paused(f"{stage} 调用失败，请检查服务或模型配置")
                    raise
                headers=getattr(getattr(exc,"response",None),"headers",{})
                try:
                    retry_after=float(headers.get("retry-after",0))
                except (ValueError,TypeError):
                    retry_after=0
                self.breakers.failure(key,retry_after)
                delay=max(retry_after,random.uniform(.5,1.0)*2**self.retry_count)
                if attempt==2 or self.retries<=0 or delay>8 or self.clock()+delay>=self.deadline:
                    self.failure=Paused(f"{stage} 暂时不可用，请稍后再试")
                    raise self.failure from exc
                self.retries-=1
                self.retry_count+=1
                self.sleep(delay)
                continue
            self.breakers.success(key)
            if self.checkpoint:
                self.checkpoint.save(result)
            return result,False

    def tool(self,name,args,fn):
        if name not in ("search_papers","retrieve_chunk"):
            raise ValueError("only local read tools may be replayed")
        signature=digest([name,args])
        self.tools=(self.tools+[signature])[-4:]
        if self.tools.count(signature)>=3:
            raise ValueError("Repeated identical read; finish using available evidence.")
        return self.perform("tool:"+name,name,args,lambda attempt:fn())
