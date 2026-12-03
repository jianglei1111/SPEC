"""Qwen3-Reranker-0.6B pointwise scorer, identical in prompt and scoring to the one used in the paper.

Optional dependency: ``pip install -e .[score]`` (torch, transformers). Units are serialised as
``"{title} [SEP] {text}"``; the score is P(yes) from the yes/no logits of the last position.
"""
from __future__ import annotations

from collections.abc import Sequence

PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
          "Instruct provided. The answer can only be yes or no.<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
INSTRUCT = "Given a web search query, retrieve relevant passages that answer the query"


def serialise(unit: dict) -> str:
    return f"{unit['title']} [SEP] {unit['text']}"


class QwenScorer:
    def __init__(self, model: str = "Qwen/Qwen3-Reranker-0.6B", device: str | None = None,
                 batch_size: int = 8, max_length: int = 8192):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype).to(self.device).eval()
        self.yes, self.no = self.tok.convert_tokens_to_ids("yes"), self.tok.convert_tokens_to_ids("no")
        self.pre = self.tok.encode(PREFIX, add_special_tokens=False)
        self.suf = self.tok.encode(SUFFIX, add_special_tokens=False)
        self.batch_size, self.max_length = batch_size, max_length

    def _batch(self, query: str, docs: Sequence[str]) -> list[float]:
        pairs = [f"<Instruct>: {INSTRUCT}\n<Query>: {query}\n<Document>: {d}" for d in docs]
        enc = self.tok(pairs, padding=False, truncation="longest_first", return_attention_mask=False,
                       max_length=self.max_length - len(self.pre) - len(self.suf))
        enc["input_ids"] = [self.pre + ids + self.suf for ids in enc["input_ids"]]
        enc = self.tok.pad(enc, padding=True, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with self.torch.inference_mode():
            logits = self.model(**enc).logits[:, -1, :]
            two = self.torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1)
            return self.torch.nn.functional.log_softmax(two, dim=1)[:, 1].exp().float().cpu().tolist()

    def score(self, query: str, units: Sequence[dict]) -> list[float]:
        docs = [serialise(u) for u in units]
        out: list[float] = []
        for i in range(0, len(docs), self.batch_size):
            out.extend(self._batch(query, docs[i:i + self.batch_size]))
        return out
