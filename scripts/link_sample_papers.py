"""Repair only empty sample placeholders after CLI bootstrap. Never replace uploads."""
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from retrieval.manifest import index_status
from retrieval.config import RetrievalConfig

def main():
    cfg=RetrievalConfig()
    if not index_status(cfg)["ready"]:
        raise RuntimeError("Build the sample index first")
    root=Path(".paperagent").resolve()
    db=sqlite3.connect((root/"workspace.sqlite3").as_uri()+"?mode=rw",uri=True)
    if db.execute("select value from settings where key='active_index'").fetchone():
        raise RuntimeError("Custom workspace index active")
    rows=db.execute("select id from papers where original is null and indexed=0 and coalesce(text,'')=''").fetchall()
    meta={x['paper_id']:x for x in map(json.loads,cfg.papers_meta_path.read_text().splitlines())}
    if not rows:return
    with sqlite3.connect(root/f"before-samples-{time.time_ns()}.sqlite3") as backup:
        db.backup(backup)
    with db:
        for (pid,) in rows:
            if pid not in meta:continue
            pdf=(cfg.corpus_dir/"papers/pdf"/(pid+".pdf")).read_bytes()
            text=(cfg.corpus_dir/"papers/text"/(pid+".txt")).read_bytes()
            for data,field in ((pdf,"pdf_sha256"),(text,"text_sha256")):
                if hashlib.sha256(data).hexdigest()!=meta[pid][field]:
                    raise ValueError(f"Unexpected source: {pid}")
            dst=root/"originals"/(hashlib.sha256(pid.encode()).hexdigest()[:24]+".pdf")
            if not dst.exists():
                with dst.open("xb") as f:f.write(pdf)
            if dst.read_bytes()!=pdf:raise ValueError("File conflict")
            db.execute("update papers set text=?, original=?, indexed=1 where id=? and original is null and indexed=0 and coalesce(text,'')=''",(text.decode(),str(dst),pid))
    print("Indexed papers with originals:",db.execute("select count(*) from papers where indexed=1 and original is not null").fetchone()[0])

if __name__=="__main__":
    main()
