import json
import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from cleansheet.api import app
from cleansheet.engine import InputError, parse, execute, metrics, preset
from cleansheet.models import ParseSettings, Schema, Operation
client = TestClient(app)
ROOT = Path(__file__).resolve().parents[1]
DEMO = (ROOT / 'data/student_records.csv').read_bytes()
def request(path, data=DEMO, **fields):
    return client.post('/api/' + path, files={'file': ('student_records.csv', data, 'text/csv')}, data={key: json.dumps(value) if isinstance(value, dict) else value for key,value in fields.items()})
def test_import_and_limits(monkeypatch):
    header, rows = parse(b'\xef\xbb\xbfid,note\n00163,"line 1\nline 2"\n\nNA,x\n', 'test.csv', ParseSettings())
    assert rows[0]['cells']['id'] == '00163' and rows[0]['cells']['note'] == 'line 1\nline 2'
    assert rows[1]['cells']['id'] == 'NA' and rows[1]['record'] == 3
    assert parse(b'id,note\n', 'test.csv', ParseSettings())[1] == []
    for data in (b'id,id\n1,2\n', b'id,note\n1\n', b'id,note\n"broken\n'):
        with pytest.raises(InputError): parse(data, 'test.csv', ParseSettings())
    with pytest.raises(InputError): parse(b'id\n1', 'test.txt', ParseSettings())
    with pytest.raises(InputError): parse(b'\xff', 'test.csv', ParseSettings())
    import cleansheet.engine as engine
    monkeypatch.setattr(engine, 'LIMIT_ROWS', 0)
    with pytest.raises(InputError): parse(b'id\n1', 'test.csv', ParseSettings())
def test_operations_and_protection():
    header, rows = parse(DEMO, 'student_records.csv', ParseSettings())
    schema = Schema.model_validate(preset(header))
    with pytest.raises(InputError): execute(header, rows, schema, [Operation(name='trim', column='student_id')])
    blank = [{'record': 2, 'cells': {**rows[0]['cells'], 'marks': ''}}]
    with pytest.raises(InputError): execute(header, blank, schema, [Operation(name='fill', column='marks', strategy='median')])
    changed, impacts = execute(header, rows, schema, [Operation(name='trim', column='department'), Operation(name='category_map', column='department', mapping={'cse':'CSE'}), Operation(name='deduplicate')])
    assert len(changed) == 5 and impacts[-1]['count'] == 1
    assert changed[0]['cells']['student_id'] == '00163'
    with pytest.raises(InputError): execute(header, rows, schema, [Operation(name='category_map', column='department', mapping={'cse':'UNKNOWN'})])
    assert metrics(header, rows, schema)['rows'] == 6
def test_api_full_flow_and_stale():
    profile = request('profile', settings={}).json()
    review = {'fingerprint': profile['fingerprint'], 'settings': profile['settings'], 'schema': profile['schema'], 'operations': []}
    planned = request('plan', review=review, mode='rules')
    assert planned.status_code == 200
    review['operations'] = planned.json()['operations']
    preview = request('preview', review=review)
    assert preview.status_code == 200, preview.text
    assert request('apply', review=review).status_code == 409
    review['preview_token'] = preview.json()['preview_token']
    applied = request('apply', review=review)
    assert applied.status_code == 200, applied.text
    assert applied.json()['csv'] == (ROOT / 'data/expected.csv').read_text()
    assert 'out_of_range' in applied.json()['issues_csv']
    assert applied.json()['audit']['removed_records'] == [5]
    assert request('apply', data=DEMO + b'\n', review=review).status_code == 409
    review['schema']['columns']['marks']['maximum'] = 99
    assert request('apply', review=review).status_code == 409
    review['operations'] = [{'name': 'shell', 'column': 'name'}]
    assert request('preview', review=review).status_code == 422
    assert request('clean').status_code == 200
def test_ai_fallback(monkeypatch):
    monkeypatch.delenv('GROQ_API_KEY', raising=False)
    profile = request('profile').json()
    review = {'fingerprint': profile['fingerprint'], 'settings': profile['settings'], 'schema': profile['schema'], 'operations': []}
    response = request('plan', review=review, mode='ai')
    assert response.status_code == 200 and response.json()['source'] == 'fallback'
    monkeypatch.setenv('GROQ_API_KEY', 'test-only')
    from langchain_groq import ChatGroq
    monkeypatch.setattr(ChatGroq, 'invoke', lambda *_: (_ for _ in ()).throw(TimeoutError()))
    response = request('plan', review=review, mode='ai')
    assert response.status_code == 200 and response.json()['source'] == 'fallback'
