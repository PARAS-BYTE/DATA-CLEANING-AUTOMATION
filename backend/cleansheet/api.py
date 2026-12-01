import json
import hmac
import os
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from .models import ParseSettings, Schema, Review
from .engine import InputError, LIMIT_BYTES, parse, preset, validate_schema, metrics, public_metrics, execute, export_csv, fingerprint, token
from .planning import generate

app = FastAPI(title='CleanSheet', version='1.0')
app.add_middleware(CORSMiddleware, allow_origins=[os.getenv('FRONTEND_ORIGIN', 'http://localhost:5173')], allow_methods=['*'], allow_headers=['*'])

@app.exception_handler(InputError)
async def input_error(_, error):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=422, content={'detail': str(error)})

def decode(model, data):
    try:
        return model.model_validate_json(data)
    except ValidationError as error:
        raise HTTPException(422, detail=error.errors(include_url=False)) from error

async def load(file, settings):
    raw = await file.read(LIMIT_BYTES + 1)
    header, rows = parse(raw, file.filename or '', settings)
    return raw, header, rows

def resulting_schema(schema, operations):
    updated = schema.model_copy(deep=True)
    for operation in operations:
        if operation.name == 'date':
            updated.columns[operation.column].date_format = '%Y-%m-%d'
    return updated

@app.get('/')
def root():
    return {'application': 'CleanSheet', 'docs': '/docs'}

@app.get('/api/health')
def health():
    return {'ready': True, 'ai_configured': bool(os.getenv('GROQ_API_KEY'))}

@app.post('/api/profile')
async def profile(file: UploadFile = File(...), settings: str = Form('{}')):
    parsed = decode(ParseSettings, settings)
    raw, header, rows = await load(file, parsed)
    schema = Schema.model_validate(preset(header))
    return {'fingerprint': fingerprint(raw), 'settings': parsed, 'header': header, 'schema': schema, 'metrics': public_metrics(metrics(header, rows, schema)), 'preview': rows[:5], 'record_number_note': 'Record is the one-based logical CSV record, including the header as record 1. Blank records are skipped.'}

@app.post('/api/plan')
async def plan(file: UploadFile = File(...), review: str = Form(...), mode: str = Form('rules')):
    context = decode(Review, review)
    raw, header, rows = await load(file, context.settings)
    if fingerprint(raw) != context.fingerprint:
        raise HTTPException(409, 'File changed since profiling')
    validate_schema(header, context.schema_config)
    if mode not in ('rules', 'ai'):
        raise HTTPException(422, 'Mode must be rules or ai')
    return generate(header, context.schema_config, metrics(header, rows, context.schema_config), mode)

@app.post('/api/preview')
async def preview(file: UploadFile = File(...), review: str = Form(...)):
    context = decode(Review, review)
    raw, header, rows = await load(file, context.settings)
    if fingerprint(raw) != context.fingerprint:
        raise HTTPException(409, 'File changed since profiling')
    updated, results = execute(header, rows, context.schema_config, context.operations)
    return {'preview_token': token(context), 'before': public_metrics(metrics(header, rows, context.schema_config)), 'after': public_metrics(metrics(header, updated, resulting_schema(context.schema_config, context.operations))), 'operations': [{k: v for k, v in result.items() if k != 'changes'} for result in results], 'rows': updated[:5]}

@app.post('/api/apply')
async def apply(file: UploadFile = File(...), review: str = Form(...)):
    context = decode(Review, review)
    if not context.preview_token or not hmac.compare_digest(context.preview_token, token(context)):
        raise HTTPException(409, 'Preview is stale or missing')
    raw, header, rows = await load(file, context.settings)
    if fingerprint(raw) != context.fingerprint:
        raise HTTPException(409, 'File changed since preview')
    updated, results = execute(header, rows, context.schema_config, context.operations)
    if len(rows) - len(updated) != sum(result['count'] for result in results if result['operation']['name'] == 'deduplicate'):
        raise HTTPException(500, 'Row reconciliation failed')
    protected = [name for name, rule in context.schema_config.columns.items() if rule.protected or rule.kind == 'identifier']
    originals = {row['record']: row['cells'] for row in rows}
    for row in updated:
        if any(row['cells'][name] != originals[row['record']][name] for name in protected):
            raise HTTPException(500, 'Protected identifier changed')
    before = metrics(header, rows, context.schema_config)
    after = metrics(header, updated, resulting_schema(context.schema_config, context.operations))
    audit = {'fingerprint': context.fingerprint, 'settings': context.settings, 'schema': context.schema_config, 'plan_source': context.plan_source, 'operations': results, 'before': before, 'after': after, 'retained_records': [row['record'] for row in updated], 'removed_records': [item['record'] for result in results for item in result['changes'] if item['after'] is None], 'unresolved_issue_count': sum(item['count'] for item in after['issues'])}
    issue_csv = export_csv(['kind', 'column', 'record', 'value', 'detail'], [{'cells': dict(zip(['kind', 'column', 'record', 'value', 'detail'], [item['kind'], item['column'] or '', str(record), value, item['detail']]))} for item in after['issues'] for record, value in item['records']], ',')
    return {'csv': export_csv(header, updated, context.settings.delimiter), 'audit': json.loads(json.dumps(audit, default=lambda obj: obj.model_dump())), 'issues_csv': issue_csv, 'rows': updated[:5]}

@app.post('/api/clean')
async def clean(file: UploadFile = File(...), settings: str = Form('{}')):
    parsed = decode(ParseSettings, settings)
    raw, header, rows = await load(file, parsed)
    schema = Schema.model_validate(preset(header))
    plan = generate(header, schema, metrics(header, rows, schema), 'rules')
    updated, results = execute(header, rows, schema, plan.operations)
    return {'csv': export_csv(header, updated, parsed.delimiter), 'operations': [{k: v for k, v in result.items() if k != 'changes'} for result in results], 'warning': 'Convenience endpoint applies local rules without review'}
