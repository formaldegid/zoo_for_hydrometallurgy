from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from typing import Any

@dataclass
class SourceRecord:
    source_name: str
    source_url: str = ""
    doi: str = ""
    title: str = ""
    compound: str = ""
    rare_earth_element: str = ""
    method: str = ""
    target_name: str = ""
    target_value: float | None = None
    unit: str = ""
    conditions: dict[str, Any] | None = None
    data_kind: str = "experimental"  # experimental / calculated / digitized_from_plot
    uncertainty: float | None = None
    raw_fields: dict[str, Any] | None = None

    def to_dict(self):
        return asdict(self)

class SourceAdapter(ABC):
    name = "abstract"
    @abstractmethod
    def collect(self, **kwargs) -> list[SourceRecord]:
        """Возвращает записи с заполненным происхождением данных."""
        raise NotImplementedError
