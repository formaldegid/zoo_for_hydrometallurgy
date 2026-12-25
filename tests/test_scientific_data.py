import tarfile, zipfile
from pathlib import Path
import pytest
from app.scientific_data import safe_extract, read_xyz, ScientificCatalog, import_table


def test_xyz_reader(tmp_path):
    p = tmp_path / 'x.xyz'
    p.write_text('2\nH2 test\nH 0 0 0\nO 0 0 1\n', encoding='utf-8')
    result = read_xyz(p)
    assert result['atom_count'] == 2
    assert result['atoms'][1]['element'] == 'O'


def test_safe_zip_extract(tmp_path):
    archive = tmp_path / 'ok.zip'
    with zipfile.ZipFile(archive, 'w') as z: z.writestr('folder/a.csv', 'x\n1\n')
    files = safe_extract(archive, tmp_path / 'out')
    assert files[0].read_text() == 'x\n1\n'


def test_zip_traversal_rejected(tmp_path):
    archive = tmp_path / 'bad.zip'
    with zipfile.ZipFile(archive, 'w') as z: z.writestr('../evil.txt', 'bad')
    with pytest.raises(ValueError): safe_extract(archive, tmp_path / 'out')


def test_catalog_records_hash_and_provenance(tmp_path):
    p = tmp_path / 'table.csv'; p.write_text('a\n1\n', encoding='utf-8')
    catalog = ScientificCatalog(tmp_path / 'catalog')
    rec = catalog.add_file(p, source='Zenodo', doi='10.1234/example', license='CC-BY-4.0')
    assert rec['sha256'] and rec['doi'] == '10.1234/example'
    assert len(catalog.list_records()) == 1


def test_import_csv(tmp_path):
    p = tmp_path / 'data.csv'; p.write_text('a,b\n1,2\n', encoding='utf-8')
    df = import_table(p)
    assert df.shape == (1, 2)
