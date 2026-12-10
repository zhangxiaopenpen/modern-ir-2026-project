#!/usr/bin/env python3
"""Build (or reuse) the cached BM25 index. Query-independent: reads only corpus text and documents.jsonl URLs.

Prints a JSON summary with build time and size (reported separately from per-query time, per SPEC.md).
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ir_baseline.config import load_config, DEFAULT_PATH  # noqa: E402
from ir_baseline.index import build_index, index_key, load_index  # noqa: E402

def index_dir(cfg, corpus=ROOT / 'corpus', cache=ROOT / 'index_cache'):
    return Path(cache) / index_key(corpus, cfg)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=DEFAULT_PATH)
    p.add_argument('--corpus', type=Path, default=ROOT / 'corpus')
    p.add_argument('--cache', type=Path, default=ROOT / 'index_cache')
    p.add_argument('--workers', type=int, default=None)
    p.add_argument('--force', action='store_true', help='rebuild even if a cached index exists')
    args = p.parse_args()
    cfg = load_config(args.config)
    out = index_dir(cfg, args.corpus, args.cache)
    if (out / 'meta.json').exists() and not args.force:
        status = 'reused'
    else:
        if out.exists():
            shutil.rmtree(out)
        tmp = out.with_name(out.name + '.tmp')
        if tmp.exists():
            shutil.rmtree(tmp)
        build_index(args.corpus, tmp, cfg, workers=args.workers)
        tmp.rename(out)  # atomic publish: a half-built index is never visible under the final key
        status = 'built'
    started = time.monotonic()
    index = load_index(out)
    index.term_id('probe')  # touch the vocabulary mmap
    load_seconds = round(time.monotonic() - started, 4)
    print(json.dumps({'status': status, 'index_dir': str(out), 'load_seconds': load_seconds,
                      **{k: index.meta[k] for k in ('n_docs', 'n_terms', 'build_seconds', 'bytes')}}, indent=2))

if __name__ == '__main__':
    main()
