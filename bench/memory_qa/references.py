"""Reference memory systems that need extra packages. Each one runs on the same local LLM as Memento.

Mem0 (Apache-2.0): `pip install mem0ai ollama`. Every memory document is passed to `Memory.add` with
fact extraction enabled, stored in an in-process Qdrant collection with the same MiniLM embedder, then the
top memories for the question are given to the same answer prompt as the other references.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

# No usage data leaves the machine: both variables are read when the packages are imported.
os.environ["MEM0_TELEMETRY"] = "False"
os.environ["ANONYMIZED_TELEMETRY"] = "False"


class Mem0:
    """Mem0 on the same local LLM and the same MiniLM embeddings.

    With `infer=True` Mem0 asks the LLM to extract facts before storing them. qwen2.5:1.5b returned no
    usable extraction (0 memories for the 40 documents of heldout-patient-00), so the reference stores
    each document as is (`infer=False`, Mem0's documented raw mode) and uses Mem0's own search.
    Set MEM0_INFER=1 to run the extraction mode.
    """

    name = "mem0"
    top_k = 5
    infer = os.environ.get("MEM0_INFER") == "1"

    def prepare(self, case) -> None:
        from mem0 import Memory

        run = sys.modules.get("run") or sys.modules["__main__"]
        self._run = run
        self._dir = tempfile.mkdtemp(prefix="mem0-")
        self._memory = Memory.from_config({
            "llm": {"provider": "ollama", "config": {"model": run.MODEL, "temperature": 0.0, "max_tokens": 400, "ollama_base_url": run.OLLAMA}},
            "embedder": {"provider": "huggingface", "config": {"model": "sentence-transformers/all-MiniLM-L6-v2", "embedding_dims": 384}},
            "vector_store": {"provider": "qdrant", "config": {"collection_name": "memories", "embedding_model_dims": 384, "path": self._dir}},
            "history_db_path": os.path.join(self._dir, "history.db"),
        })
        self._user = case.snapshot.patient.patient_id
        self.stored = 0
        for text in run.documents(case):
            try:
                result = self._memory.add(text, user_id=self._user, infer=self.infer)
                self.stored += len(result.get("results", []))
            except Exception as error:  # a malformed extraction from the small LLM must not stop the run
                print(f"mem0 add failed: {error}", flush=True)
        print(f"mem0 {case.snapshot.patient.patient_id}: {self.stored} memories stored", flush=True)
        self._today = run.today_line(case)

    def answer(self, case, question: str) -> str:
        found = self._memory.search(question, filters={"user_id": self._user}, top_k=self.top_k)
        context = "\n".join(f"- {item['memory']}" for item in found.get("results", []))
        return self._run.chat([
            {"role": "system", "content": self._run.REFERENCE_SYSTEM_PROMPT},
            {"role": "user", "content": f"{self._today}\n\nMémoire :\n{context}\n\nQuestion : {question}"},
        ])

    def close(self) -> None:
        shutil.rmtree(self._dir, ignore_errors=True)


EXTRA_SYSTEMS = {"mem0": Mem0}
