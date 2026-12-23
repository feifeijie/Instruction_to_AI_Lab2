"""Check a fresh run against the recorded SHA-256 digests (timings excluded)."""
from pathlib import Path
import csv,hashlib,sys
root = Path(__file__).resolve().parent
out = Path(sys.argv[1]) if len(sys.argv)>1 else root/'repeat'
bad=[]
with (root/'records'/'reproduction.csv').open(encoding='utf-8') as f:
    rows=list(csv.DictReader(f))
for row in rows:
    if row['file']=='timings.csv':
        continue
    path=out/row['file']
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
        bad.append(row['file'])
print('Compared',len(rows)-1,'files, excluding timings.')
print('Mismatches:',bad)
sys.exit(int(bool(bad)))
