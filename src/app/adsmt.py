"""AdsMT dataset registry and optional download helpers."""
from __future__ import annotations
from pathlib import Path
from .zenodo import ZenodoClient
from .scientific_data import safe_extract

ADS_MT_RECORD_ID = '12104162'
ADS_MT_REPOSITORY = 'https://github.com/schwallergroup/AdsMT'
ADS_MT_ARTICLE_DOI = '10.1038/s41467-025-58499-7'

class AdsMTManager:
    DATASETS = ('Alloy-GMAE.tar.gz', 'FG-GMAE.tar.gz', 'OCD-GMAE.tar.gz', 'OC20-LMAE.tar.gz')
    def __init__(self, data_root):
        self.root = Path(data_root) / 'adsmt'; self.root.mkdir(parents=True, exist_ok=True)
        self.zenodo = ZenodoClient(); self.record = None

    def metadata(self):
        self.record = self.zenodo.get_record(ADS_MT_RECORD_ID)
        return self.record

    def download_dataset(self, filename: str):
        if filename not in self.DATASETS: raise ValueError('Неизвестный датасет AdsMT')
        record = self.record or self.metadata()
        entry = next((f for f in record['files'] if f['key'] == filename), None)
        if not entry: raise FileNotFoundError(f'{filename} отсутствует в записи Zenodo')
        dest = self.root / filename
        self.zenodo.download(entry['download'], str(dest))
        extract_dir = self.root / filename.replace('.tar.gz', '')
        extracted = safe_extract(dest, extract_dir)
        return {'archive': str(dest), 'directory': str(extract_dir),
                'files': [str(p) for p in extracted], 'record': record}
