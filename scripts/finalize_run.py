#!/usr/bin/env python3
"""Append reproducibility metadata (config hash, index key/cost, library versions) to run_info.json.

Atomic write; never changes the fields the course checker validates.
"""
import argparse
import json
import os
import platform
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ir_baseline.config import DEFAULT_PATH, config_hash, load_config  # noqa: E402
from ir_baseline.index import index_key  # noqa: E402

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--config', type=Path, default=Path(os.environ.get('IR_BASELINE_CONFIG') or DEFAULT_PATH))
    args = p.parse_args()
    info_path = args.run_dir / 'run_info.json'
    info = json.loads(info_path.read_text(encoding='utf-8'))
    cfg = load_config(args.config)
    key = index_key(ROOT / 'corpus', cfg)
    meta = json.loads((ROOT / 'index_cache' / key / 'meta.json').read_text(encoding='utf-8'))
    import numpy, scipy
    from importlib.metadata import PackageNotFoundError, version
    try:
        stemmer = version('PyStemmer')
    except PackageNotFoundError:
        stemmer = None
    info.update({
        'method_config': str(args.config.relative_to(ROOT)) if args.config.is_relative_to(ROOT) else str(args.config),
        'config_sha256': config_hash(cfg), 'tuned_on': cfg.get('tuned_on'),
        'index_key': key, 'index_build_seconds': meta['build_seconds'], 'index_bytes': meta['bytes'],
        'index_n_terms': meta['n_terms'], 'model_calls': 0, 'network_used': False,
        'library_versions': {'python': platform.python_version(), 'numpy': numpy.__version__,
                             'scipy': scipy.__version__, 'pystemmer': stemmer},
        'hardware': {'platform': platform.platform(), 'cpu_count': os.cpu_count(), 'gpu': None},
    })
    fd, tmp = tempfile.mkstemp(dir=args.run_dir, prefix='.run_info.', suffix='.tmp')
    with os.fdopen(fd, 'w', encoding='utf-8') as fh:
        fh.write(json.dumps(info, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, info_path)
    print(f'run_info.json updated: config_sha256={info["config_sha256"][:12]} index={key}')

if __name__ == '__main__':
    main()
