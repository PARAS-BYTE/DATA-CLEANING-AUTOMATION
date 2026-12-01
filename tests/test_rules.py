import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from cleansheet.engine import parse, execute, metrics, InputError, export_csv
from cleansheet.models import ParseSettings, Schema, Operation, DateOrder

def dataset(data, rules):
    header, rows = parse(data.encode(), 'input.csv', ParseSettings())
    return header, rows, Schema.model_validate({'columns': rules})

def test_numeric_median_and_format():
    header, rows, schema = dataset('id,amount\n001,"1,200.50"\n002,\n003,8\n', {'amount': {'kind': 'number'}})
    normalized, changes = execute(header, rows, schema, [Operation(name='number', column='amount', decimal='.', grouping=','), Operation(name='fill', column='amount', strategy='median')])
    assert normalized[0]['cells']['amount'] == '1200.50'
    assert normalized[1]['cells']['amount'] == '604.25'
    assert changes[1]['count'] == 1
    with pytest.raises(InputError): execute(header, rows, schema, [Operation(name='number', column='amount', decimal=',', grouping=',')])
    nan_header, nan_rows, nan_schema = dataset('amount\nNaN\n', {'amount': {'kind': 'number'}})
    assert any(item['kind'] == 'invalid_format' for item in metrics(nan_header, nan_rows, nan_schema)['issues'])

def test_date_and_order():
    header, rows, schema = dataset('start_date,end_date\n03/04/2026,02/04/2026\n', {'start_date': {'kind': 'date', 'date_format': '%d/%m/%Y'}, 'end_date': {'kind': 'date', 'date_format': '%d/%m/%Y'}})
    schema.date_orders = [DateOrder(start='start_date', end='end_date')]
    assert any(issue['kind'] == 'date_order' for issue in metrics(header, rows, schema)['issues'])
    updated, _ = execute(header, rows, schema, [Operation(name='date', column='start_date', date_format='%d/%m/%Y')])
    assert updated[0]['cells']['start_date'] == '2026-04-03'

def test_created_duplicate_and_round_trip():
    header, rows, schema = dataset('id,label\n001, CSE \n001,CSE\n', {'id': {'kind': 'identifier', 'protected': True}, 'label': {'kind': 'text'}})
    updated, results = execute(header, rows, schema, [Operation(name='trim', column='label'), Operation(name='deduplicate')])
    assert results[1]['count'] == 1 and updated[0]['cells']['id'] == '001'
    original = 'id,note\n001,"comma, and\nmultiline"\n'
    h, r = parse(original.encode(), 'input.csv', ParseSettings())
    assert export_csv(h, r, ',') == original

def test_category_mapping_and_ambiguous_date():
    header, rows, schema = dataset('category,date\ncse,03/04/2026\n', {'category': {'kind': 'category', 'categories': ['CSE']}, 'date': {'kind': 'date'}})
    assert any(item['kind'] == 'ambiguous_date' for item in metrics(header, rows, schema)['issues'])
    updated, results = execute(header, rows, schema, [Operation(name='category_map', column='category', mapping={'cse': 'CSE'})])
    assert updated[0]['cells']['category'] == 'CSE' and results[0]['count'] == 1
    with pytest.raises(ValueError):
        Operation(name='trim', column='category', scope='shell')

def test_iqr_and_column_limit(monkeypatch):
    header, rows, schema = dataset('amount\n1\n2\n3\n4\n100\n', {'amount': {'kind': 'number', 'iqr': True}})
    assert any(item['kind'] == 'iqr_outlier' for item in metrics(header, rows, schema)['issues'])
    import cleansheet.engine as engine
    monkeypatch.setattr(engine, 'LIMIT_COLUMNS', 0)
    with pytest.raises(InputError):
        parse(b'amount\n1\n', 'input.csv', ParseSettings())
