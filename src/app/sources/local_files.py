from pathlib import Path
from .base import SourceAdapter, SourceRecord
from ..data_service import load_dataset

class LocalFileAdapter(SourceAdapter):
    name = "local_table"
    def collect(self, path, **kwargs):
        df = load_dataset(path)
        records = []
        for row in df.to_dict(orient="records"):
            records.append(SourceRecord(
                source_name=Path(path).name,
                source_url="",
                title="Импортированная локальная таблица",
                raw_fields=row,
                data_kind="experimental"
            ))
        return records
