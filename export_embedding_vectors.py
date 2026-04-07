#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从本地 FAISS 索引 + metadata 中按产品名取出一条 embedding（JSON）。
不依赖 rag_evaluation 的 app 包，仅需 numpy、faiss。
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import faiss
import numpy as np

# 本工具根目录（脚本所在目录）
TOOL_ROOT = Path(__file__).resolve().parent


def load_vector_db(index_path: Path, metadata_path: Path):
    """加载与 rag_evaluation 建库脚本相同的文件格式。"""
    if not index_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"需要同时存在:\n  {index_path}\n  {metadata_path}")
    index = faiss.read_index(str(index_path))
    with open(metadata_path, "rb") as f:
        metadata = pickle.load(f)
    return index, metadata


def _normalize_name(s: str) -> str:
    return " ".join((s or "").replace("\xa0", " ").split())


def _meta_original_name(row) -> str:
    if isinstance(row, dict):
        return _normalize_name(str(row.get("original_name") or row.get("name") or ""))
    return _normalize_name(str(row))


def _resolve_index_auto(metadata: list, product_query: str) -> list[int]:
    q = _normalize_name(product_query)
    if not q:
        return []
    qf = q.casefold()

    def exact() -> list[int]:
        return [i for i, row in enumerate(metadata) if _meta_original_name(row) == q]

    def icase() -> list[int]:
        return [
            i for i, row in enumerate(metadata) if _meta_original_name(row).casefold() == qf
        ]

    def contains() -> list[int]:
        out = []
        for i, row in enumerate(metadata):
            name = _meta_original_name(row).casefold()
            if qf in name or name in qf:
                out.append(i)
        return out

    for fn in (exact, icase, contains):
        hit = fn()
        if hit:
            return hit
    return []


def main() -> None:
    p = argparse.ArgumentParser(description="按产品名从向量库导出一条 embedding（JSON）")
    p.add_argument(
        "--company",
        type=str,
        default="",
        help="公司 slug；向量库路径为 <本工具>/embedding_data/<company>/（与 --db-dir 二选一）",
    )
    p.add_argument(
        "--db-dir",
        type=Path,
        default=None,
        help="含 vector_db.index 与 vector_db_metadata.pkl 的目录（优先于 --company）",
    )
    p.add_argument("--product", type=str, required=True, help="产品名（与 metadata 中 original_name 匹配）")
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="将 JSON 写入文件；默认打印到 stdout",
    )
    args = p.parse_args()

    if args.db_dir is not None:
        db_dir = args.db_dir.expanduser().resolve()
    else:
        slug = (args.company or "").strip()
        if not slug:
            sys.exit("请指定 --company，或使用 --db-dir 指向向量库目录")
        db_dir = (TOOL_ROOT / "embedding_data" / slug).resolve()

    idx_path = db_dir / "vector_db.index"
    meta_path = db_dir / "vector_db_metadata.pkl"

    try:
        index, meta = load_vector_db(idx_path, meta_path)
    except FileNotFoundError as e:
        sys.exit(str(e))

    n = min(index.ntotal, len(meta))
    meta = meta[:n]

    indices = _resolve_index_auto(meta, args.product)
    if not indices:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "no_match",
                    "db_dir": str(db_dir),
                    "product_query": args.product,
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        sys.exit(2)

    if len(indices) > 1:
        samples = [
            {"faiss_id": i, "original_name": _meta_original_name(meta[i])} for i in indices[:20]
        ]
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "ambiguous",
                    "message": "匹配到多条，请改用更精确的产品名",
                    "matches": samples,
                    "total_matches": len(indices),
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        sys.exit(3)

    i = indices[0]
    row = meta[i]
    vec = np.asarray(index.reconstruct(int(i)), dtype=np.float32)
    name = _meta_original_name(row)

    slug_out = args.company.strip() if args.company.strip() else db_dir.name
    out_obj = {
        "ok": True,
        "company": slug_out,
        "db_dir": str(db_dir),
        "faiss_id": i,
        "original_name": name,
        "embedding_dim": int(vec.shape[0]),
        "vector": vec.tolist(),
    }

    text = json.dumps(out_obj, ensure_ascii=False)
    if args.output:
        out = args.output.expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"已写入 {out}", file=sys.stderr)
    else:
        print(text)


if __name__ == "__main__":
    main()
