"""Scientific data import, safe archive extraction and provenance catalog."""
from __future__ import annotations
import hashlib, json, os, tarfile, zipfile, shutil
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

TABLE_EXTS = {'.csv', '.tsv', '.xlsx', '.xls', '.json', '.parquet'}
STRUCT_EXTS = {'.xyz', '.extxyz', '.cif'}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def safe_extract(archive: str | Path, destination: str | Path) -> list[Path]:
    """Extract zip/tar archives while rejecting path traversal and links."""
    archive, dest = Path(archive), Path(destination).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    extracted = []
    def target(name):
        p = (dest / name).resolve()
        if p != dest and dest not in p.parents:
            raise ValueError(f'Небезопасный путь в архиве: {name}')
        return p
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if info.is_dir():
                    target(info.filename).mkdir(parents=True, exist_ok=True); continue
                out = target(info.filename); out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, out.open('wb') as dst: shutil.copyfileobj(src, dst)
                extracted.append(out)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive, 'r:*') as t:
            for member in t.getmembers():
                if not (member.isfile() or member.isdir()):
                    continue
                out = target(member.name)
                if member.isdir(): out.mkdir(parents=True, exist_ok=True); continue
                out.parent.mkdir(parents=True, exist_ok=True)
                src = t.extractfile(member)
                if src:
                    with src, out.open('wb') as dst: shutil.copyfileobj(src, dst)
                    extracted.append(out)
    else:
        raise ValueError('Поддерживаются ZIP, TAR, TAR.GZ и TGZ.')
    return extracted


def read_xyz(path: str | Path) -> dict:
    """Read a simple XYZ/extXYZ frame without requiring ASE."""
    lines = Path(path).read_text(encoding='utf-8', errors='replace').splitlines()
    if len(lines) < 2: raise ValueError('Некорректный XYZ: недостаточно строк')
    n = int(lines[0].strip())
    if len(lines) < n + 2: raise ValueError('Некорректный XYZ: число атомов не совпадает')
    atoms = []
    for line in lines[2:2+n]:
        parts = line.split()
        if len(parts) < 4: raise ValueError(f'Некорректная строка атома: {line}')
        atoms.append({'element': parts[0], 'x': float(parts[1]), 'y': float(parts[2]), 'z': float(parts[3])})
    return {'path': str(path), 'atom_count': n, 'comment': lines[1], 'atoms': atoms}


def inspect_structure(path: str | Path) -> dict:
    p = Path(path); ext = p.suffix.lower()
    if ext in {'.xyz', '.extxyz'}: return read_xyz(p)
    if ext == '.cif':
        try:
            from ase.io import read
        except ImportError as e:
            raise RuntimeError('Для чтения CIF установите ASE: pip install ase') from e
        atoms = read(str(p))
        return {'path': str(p), 'atom_count': len(atoms), 'formula': atoms.get_chemical_formula(),
                'cell': atoms.cell.array.tolist(), 'pbc': atoms.pbc.tolist()}
    raise ValueError(f'Неизвестный формат структуры: {ext}')


def import_table(path: str | Path) -> pd.DataFrame:
    p = Path(path); ext = p.suffix.lower()
    if ext == '.csv': return pd.read_csv(p)
    if ext == '.tsv': return pd.read_csv(p, sep='\t')
    if ext in {'.xlsx', '.xls'}: return pd.read_excel(p)
    if ext == '.json':
        try: return pd.read_json(p)
        except ValueError: return pd.read_json(p, lines=True)
    if ext == '.parquet': return pd.read_parquet(p)
    raise ValueError(f'Неподдерживаемый табличный формат: {ext}')


class ScientificCatalog:
    def __init__(self, root: str | Path):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / 'catalog.json'
        if not self.db.exists(): self.db.write_text('[]', encoding='utf-8')

    def list_records(self): return json.loads(self.db.read_text(encoding='utf-8'))

    def add_file(self, path: str | Path, *, source='local', title='', doi='', license='', url='', notes='') -> dict:
        p = Path(path).resolve()
        record = {'id': hashlib.sha256((str(p)+str(p.stat().st_mtime_ns)).encode()).hexdigest()[:16],
                  'title': title or p.name, 'file_name': p.name, 'local_path': str(p),
                  'format': p.suffix.lower().lstrip('.'), 'size_bytes': p.stat().st_size,
                  'sha256': sha256_file(p), 'source': source, 'source_url': url, 'doi': doi,
                  'license': license, 'notes': notes,
                  'imported_at': datetime.now(timezone.utc).isoformat()}
        records = self.list_records()
        if not any(x['sha256'] == record['sha256'] for x in records): records.append(record)
        self.db.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
        return record
