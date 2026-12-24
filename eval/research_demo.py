import json
import sys
from pathlib import Path
from datetime import datetime
from pipeline.research import Supervisor, research_backend
from local_env import load_local_env
from config import load_config
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher


def main():
    home = Path.home()/"PaperAgent"
    search = HybridSearcher(RetrievalConfig(corpus_dir=home/"corpus",cache_dir=home/".cache/models"))
    question = " ".join(sys.argv[1:]) or "比较 Self-RAG 和 Toolformer 如何学习在生成过程中使用外部信息？"
    load_local_env(home/".env")
    result = Supervisor(search, model=research_backend(load_config()), publish=lambda e:print(e["message"],flush=True)).run(question)
    folder = Path("benchmarks/research")/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    (folder/"trace.json").write_text(json.dumps(dict(result.trace.to_dict(), usage=result.usage), ensure_ascii=False, indent=2), encoding="utf8")
    (folder/"REPORT.md").write_text("# "+question+"\n\n"+result.answer+"\n", encoding="utf8")
    print(folder, result.trace.status, result.answer[:500])


if __name__ == "__main__":
    main()
