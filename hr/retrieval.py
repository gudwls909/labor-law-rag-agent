"""조문 검색: 키워드(BM25) / 임베딩 / 둘 다(hybrid).

BM25는 한국어 형태소 분석기 없이 글자 2-gram으로 한다. "연차휴가를", "연차를"처럼 조사가 붙어도 "연차"가 겹치기 때문이다.
임베딩은 OpenAI text-embedding-3-small. 조문 임베딩은 한 번 계산해 파일로 저장한다.
"""

import json
import math
import os
import re
from collections import Counter

import numpy as np

from hr import corpus

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMB_CACHE = os.path.join(ROOT, "data", "emb_text-embedding-3-small.npy")
EMB_MODEL = "text-embedding-3-small"


def doc_text(c):
    return f"{c['law']} {c['article']} {c['title']}\n{c['text']}"


def bigrams(s):
    s = re.sub(r"\s+", "", s.lower())
    return [s[i:i + 2] for i in range(len(s) - 1)]


class BM25:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = chunks
        self.tfs = [Counter(bigrams(doc_text(c))) for c in chunks]
        self.lens = [sum(t.values()) for t in self.tfs]
        self.avg = sum(self.lens) / len(self.lens)
        df = Counter(g for t in self.tfs for g in t)
        n = len(chunks)
        self.idf = {g: math.log(1 + (n - d + 0.5) / (d + 0.5)) for g, d in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query):
        q = Counter(bigrams(query))
        out = np.zeros(len(self.chunks))
        for i, (tf, L) in enumerate(zip(self.tfs, self.lens)):
            s = 0.0
            for g in q:
                f = tf.get(g)
                if f:
                    s += self.idf[g] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out[i] = s
        return out


def embed(texts, client=None):
    from openai import OpenAI
    client = client or OpenAI()
    out = []
    for i in range(0, len(texts), 100):
        r = client.embeddings.create(model=EMB_MODEL, input=texts[i:i + 100])
        out += [d.embedding for d in r.data]
    v = np.array(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class Embedding:
    def __init__(self, chunks, client=None):
        self.chunks, self.client = chunks, client
        # 대화에서 뽑은 지식은 실행마다 내용이 달라 캐시하지 않고 매번 계산한다 (몇십 개라 싸다)
        base = [c for c in chunks if c.get("kind") not in ("대화", "피드백")]
        ids_path = EMB_CACHE + ".ids.json"
        ids = [c["id"] for c in base]
        if os.path.exists(EMB_CACHE) and json.load(open(ids_path)) == ids:  # 조문이 바뀌면 다시 계산
            vecs = np.load(EMB_CACHE)
        else:
            vecs = embed([doc_text(c) for c in base], client)
            np.save(EMB_CACHE, vecs)
            json.dump(ids, open(ids_path, "w"), ensure_ascii=False)
        extra = [c for c in chunks if c.get("kind") in ("대화", "피드백")]
        by = dict(zip(ids, vecs)) | dict(zip([c["id"] for c in extra], embed([doc_text(c) for c in extra], client) if extra else []))
        self.vecs = np.stack([by[c["id"]] for c in chunks])

    def scores(self, query):
        return self.vecs @ embed([query], self.client)[0]


class Retriever:
    def __init__(self, mode, chunks=None, client=None, expand=None):
        """expand: None | "out" (검색된 조문이 참조하는 조문을 바로 뒤에 넣기) | "both" (그 조문을 참조하는 조문도)"""
        self.chunks = chunks or corpus.load()
        self.mode, self.expand = mode, expand
        self.bm25 = BM25(self.chunks) if mode in ("bm25", "hybrid") else None
        self.emb = Embedding(self.chunks, client) if mode in ("embed", "hybrid") else None
        if expand:
            from hr import graph
            self.by_id = {c["id"]: c for c in self.chunks}
            self.out, self.inn = graph.build(self.chunks)

    def search(self, query, k=5):
        ranked = self._rank(query)
        if not self.expand:
            return ranked[:k]
        got, seen = [], set()
        for c in ranked:  # 순위대로 넣고, 넣을 때마다 이웃 조문을 바로 뒤에 (결과 개수 k는 그대로)
            for cid in [c["id"]] + self.out.get(c["id"], []) + (self.inn.get(c["id"], []) if self.expand == "both" else []):
                if cid not in seen:
                    seen.add(cid)
                    got.append(self.by_id[cid])
                if len(got) == k:
                    return got
        return got

    def _rank(self, query):
        if self.mode == "bm25":
            s = self.bm25.scores(query)
        elif self.mode == "embed":
            s = self.emb.scores(query)
        else:  # hybrid: 순위 합치기 (RRF). 점수 크기가 달라서 순위로 합친다
            s = np.zeros(len(self.chunks))
            for part in (self.bm25.scores(query), self.emb.scores(query)):
                ranks = np.empty(len(part))
                ranks[np.argsort(-part)] = np.arange(len(part))
                s += 1.0 / (60 + ranks)
        return [self.chunks[i] for i in np.argsort(-s)]
