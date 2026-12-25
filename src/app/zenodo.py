"""Read-only client for the public Zenodo Records API."""
from __future__ import annotations
import requests
import hashlib
from urllib.parse import quote

API = 'https://zenodo.org/api/records'

class ZenodoClient:
    def __init__(self, timeout=30): self.timeout = timeout

    def search(self, query: str, size: int = 20, page: int = 1):
        r = requests.get(API, params={'q': query, 'size': min(max(int(size), 1), 100), 'page': page,
                                      'sort': 'mostrecent'}, timeout=self.timeout,
                         headers={'User-Agent': 'RareEarthAIZoo/0.3 (research data discovery)'})
        r.raise_for_status(); data = r.json()
        return [self.normalize(x) for x in data.get('hits', {}).get('hits', [])]

    def get_record(self, record_id: str):
        r = requests.get(f'{API}/{quote(str(record_id), safe="")}', timeout=self.timeout)
        r.raise_for_status(); return self.normalize(r.json())

    @staticmethod
    def normalize(item):
        md = item.get('metadata', {})
        creators = md.get('creators', [])
        files = item.get('files', [])
        return {'id': str(item.get('id', '')), 'title': md.get('title', 'Без названия'),
                'doi': md.get('doi', ''), 'description': md.get('description', ''),
                'publication_date': md.get('publication_date', ''),
                'creators': [x.get('name', '') for x in creators],
                'license': (md.get('license') or {}).get('id', ''),
                'keywords': md.get('keywords', []), 'url': item.get('links', {}).get('html', ''),
                'files': [{'key': f.get('key', ''), 'size': f.get('size', 0),
                           'download': f.get('links', {}).get('self', ''),
                           'checksum': f.get('checksum', '')} for f in files]}

    def download(self, file_url: str, destination: str):
        with requests.get(file_url, stream=True, timeout=(15, 120)) as r:
            r.raise_for_status()
            with open(destination, 'wb') as f:
                for chunk in r.iter_content(1024 * 1024):
                    if chunk: f.write(chunk)
        return destination
