"""Generate retrieval-only text. Never put a hypothesis in the evidence store."""
import json
import os
import subprocess
import urllib.request


def generate(query, timeout=30):
    payload = dict(model="qwen3.5:4b",stream=False,think=False,
                   options=dict(num_ctx=2048,temperature=0,num_predict=72,seed=42),
                   messages=[dict(role="system",content="Write a hypothetical English research paper passage "
                     "answering the query in 30 words. Preserve paper names. Use technical terms. "
                     "Do not invent numbers or references. Output plain passage only."),
                     dict(role="user",content=query)])
    local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url="http://127.0.0.1:11434/api/chat"
    body=json.dumps(payload).encode()
    if os.getenv("PAPERAGENT_WINDOWS_OLLAMA")=="1":
        try:
            data=json.loads(subprocess.run(
                ["/mnt/c/Windows/System32/curl.exe","-q","--noproxy","*","-fsS","--max-time",str(timeout),
                 "-H","Content-Type: application/json","--data-binary","@-",url],
                input=body,capture_output=True,check=True,timeout=timeout+2).stdout)
        except subprocess.SubprocessError as exc:
            raise OSError("Local Ollama unavailable") from exc
    else:
        with local.open(url,body,timeout=timeout) as r:
            data=json.load(r)
    text=data["message"]["content"].strip()
    if not text:
        raise ValueError("empty hypothesis")
    return text
