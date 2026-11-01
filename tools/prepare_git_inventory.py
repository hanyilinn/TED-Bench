"""Inventory Git candidates without printing credentials or staging files."""
from pathlib import Path
from collections import Counter
import argparse
import ast
import csv
import hashlib
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    'private_key': re.compile(r'-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----'),
    'github_token': re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b'),
    'aws_access_key': re.compile(r'\bAKIA[A-Z0-9]{16}\b'),
    'literal_credential': re.compile(r'''(?im)^\s*(?:password|passwd|api_key|access_token|secret_key)\s*=\s*["'][^"'\s]{8,}["']'''),
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='audit/2026-11-01/git_candidates.json')
    args = parser.parse_args()
    raw = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=ROOT)
    paths = sorted(set(p.decode('utf-8') for p in raw.split(b'\0') if p))
    rows, flags, code = [], [], []
    for name in paths:
        p = ROOT / name
        if not p.is_file():
            continue
        data = p.read_bytes()
        txt = data.decode('utf-8-sig', errors='replace')
        rows.append({'path': name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
        for kind, pattern in PATTERNS.items():
            for match in pattern.finditer(txt):
                flags.append({'path': name, 'line': txt[:match.start()].count('\n') + 1, 'kind': kind})
        if b'\0' in data or len(data) > 2_000_000:
            flags.append({'path': name, 'kind': 'binary_or_large'})
        if p.suffix == '.py':
            try:
                tree = ast.parse(txt)
                imports = sorted({n.names[0].name.split('.')[0] if isinstance(n, ast.Import) else (n.module or '').split('.')[0] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))})
                code.append({'path': name, 'lines': len(txt.splitlines()), 'imports': ';'.join(imports)})
            except SyntaxError:
                flags.append({'path': name, 'kind': 'syntax_error'})
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {'file_count': len(rows), 'bytes': sum(r['bytes'] for r in rows), 'suffix_counts': dict(Counter(Path(r['path']).suffix for r in rows)), 'flags': flags, 'files': rows, 'scope': 'Heuristic scan; not a license or comprehensive secret audit.'}
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    out.with_suffix('.paths').write_bytes(b'\0'.join(r['path'].encode('utf-8') for r in rows) + b'\0')
    with (out.parent / 'CODE_INVENTORY.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['path', 'lines', 'imports'])
        writer.writeheader()
        writer.writerows(code)
    print(json.dumps({k: v for k, v in report.items() if k != 'files'}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
