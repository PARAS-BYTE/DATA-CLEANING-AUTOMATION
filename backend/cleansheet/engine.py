import csv
import hashlib
import hmac
import io
import json
import os
import re
import secrets
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
from statistics import median, quantiles
from .models import ParseSettings, Schema, Operation, Review

class InputError(ValueError):
    pass

LIMIT_ROWS = int(os.getenv('MAX_ROWS', '10000'))
LIMIT_COLUMNS = int(os.getenv('MAX_COLUMNS', '100'))
LIMIT_BYTES = int(os.getenv('MAX_UPLOAD_BYTES', '5242880'))
SAMPLE = 5
PREVIEW_SECRET = secrets.token_bytes(32)

def fingerprint(raw):
    return hashlib.sha256(raw).hexdigest()

def parse(raw: bytes, filename: str, settings: ParseSettings):
    if not filename.lower().endswith('.csv'):
        raise InputError('A .csv file is required')
    if len(raw) > LIMIT_BYTES:
        raise InputError(f'File exceeds {LIMIT_BYTES} bytes')
    if not raw:
        raise InputError('CSV is empty')
    try:
        content = raw.decode('utf-8-sig')
    except UnicodeDecodeError as error:
        raise InputError('Only UTF-8 CSV is supported') from error
    try:
        reader = csv.reader(io.StringIO(content, newline=''), delimiter=settings.delimiter, strict=True)
        header = next(reader, None)
        if not header or not any(header):
            raise InputError('CSV header is empty')
        if len(header) > LIMIT_COLUMNS:
            raise InputError(f'CSV exceeds {LIMIT_COLUMNS} columns')
        if any(not name.strip() for name in header) or len(set(header)) != len(header):
            raise InputError('Headers must be nonempty and unique')
        rows = []
        for record in reader:
            if not record or all(value == '' for value in record):
                continue
            if len(record) != len(header):
                raise InputError(f'Ragged CSV record near physical line {reader.line_num}')
            rows.append({'record': len(rows) + 2, 'cells': dict(zip(header, record))})
            if len(rows) > LIMIT_ROWS:
                raise InputError(f'CSV exceeds {LIMIT_ROWS} rows')
    except csv.Error as error:
        raise InputError(f'Malformed CSV: {error}') from error
    return header, rows

def preset(header):
    columns = {}
    for name in header:
        low = name.lower()
        if low in ('student_id', 'id'):
            columns[name] = {'kind': 'identifier', 'required': True, 'unique': True, 'protected': True, 'pattern': r'^\d{5}$'}
        elif low in ('marks', 'mark', 'score'):
            columns[name] = {'kind': 'number', 'minimum': 0, 'maximum': 100, 'placeholders': ['?']}
        elif low in ('department', 'course'):
            columns[name] = {'kind': 'category', 'categories': ['CSE', 'ECE', 'ME'], 'placeholders': ['?']}
        elif low.endswith('date'):
            columns[name] = {'kind': 'date', 'date_format': '%d/%m/%Y', 'placeholders': ['?']}
        else:
            columns[name] = {'kind': 'text', 'placeholders': ['?']}
    return {'columns': columns, 'date_orders': [{'start': 'start_date', 'end': 'end_date'}] if 'start_date' in header and 'end_date' in header else []}

def validate_schema(header, schema: Schema):
    unknown = set(schema.columns) - set(header)
    if unknown:
        raise InputError(f'Unknown schema columns: {sorted(unknown)}')
    for name, rule in schema.columns.items():
        if rule.pattern:
            try:
                re.compile(rule.pattern)
            except re.error as error:
                raise InputError(f'Invalid pattern for {name}: {error}') from error
        if rule.minimum is not None and rule.maximum is not None and rule.minimum > rule.maximum:
            raise InputError(f'Invalid range for {name}')
        if rule.iqr and rule.kind != 'number':
            raise InputError(f'IQR requires numeric column {name}')
    for order in schema.date_orders:
        if order.start not in header or order.end not in header:
            raise InputError('Date order references an unknown column')

def issue(kind, column, records, detail='', status='violation'):
    return {'kind': kind, 'column': column, 'count': len(records), 'records': records, 'examples': records[:SAMPLE], 'detail': detail, 'status': status}

def metrics(header, rows, schema: Schema):
    issues = []
    columns = {}
    for name in header:
        rule = schema.columns.get(name)
        values = [(row['record'], row['cells'][name]) for row in rows]
        missing = [(number, value) for number, value in values if value == '' or rule and value in rule.placeholders]
        counts = Counter(value for _, value in values if value != '')
        summary = {'missing': len(missing), 'distinct': len(counts), 'frequent': counts.most_common(5), 'examples': values[:SAMPLE], 'kind': rule.kind if rule else 'text'}
        invalid = []
        numeric = []
        dates = []
        for number, value in values:
            if value == '' or rule and value in rule.placeholders:
                continue
            if rule:
                if rule.pattern and not re.fullmatch(rule.pattern, value):
                    invalid.append((number, value))
                if rule.kind == 'number':
                    try:
                        parsed = Decimal(value)
                        if not parsed.is_finite():
                            raise InvalidOperation
                        numeric.append((number, parsed))
                        if rule.minimum is not None and parsed < Decimal(str(rule.minimum)) or rule.maximum is not None and parsed > Decimal(str(rule.maximum)):
                            issues.append(issue('out_of_range', name, [(number, value)]))
                    except InvalidOperation:
                        invalid.append((number, value))
                if rule.kind == 'date':
                    if rule.date_format:
                        try:
                            dates.append((number, datetime.strptime(value, rule.date_format)))
                        except ValueError:
                            invalid.append((number, value))
                    else:
                        issues.append(issue('ambiguous_date', name, [(number, value)], status='suspicious'))
                if rule.categories and value not in rule.categories:
                    invalid.append((number, value))
        summary['parse_success'] = len(numeric) if rule and rule.kind == 'number' else len(dates) if rule and rule.kind == 'date' else None
        columns[name] = summary
        if missing:
            issues.append(issue('missing', name, missing, status='violation' if rule and rule.required else 'suspicious'))
        if invalid:
            issues.append(issue('invalid_format', name, invalid))
        if rule and rule.unique:
            groups = defaultdict(list)
            for number, value in values:
                if value:
                    groups[value].append(number)
            for value, numbers in groups.items():
                if len(numbers) > 1:
                    matching = [row['cells'] for row in rows if row['record'] in numbers]
                    repeated = issue('repeated_key', name, [(number, value) for number in numbers], 'identical' if all(item == matching[0] for item in matching) else 'conflicting')
                    repeated['comparison'] = [{'record': number, 'cells': cells} for number, cells in zip(numbers[:2], matching[:2])]
                    issues.append(repeated)
        if rule and rule.iqr and len(numeric) >= 4:
            q1, _, q3 = quantiles([float(value) for _, value in numeric], n=4, method='inclusive')
            if q3 > q1:
                outliers = [(number, str(value)) for number, value in numeric if float(value) < q1 - 1.5 * (q3-q1) or float(value) > q3 + 1.5 * (q3-q1)]
                if outliers:
                    issues.append(issue('iqr_outlier', name, outliers, status='suspicious'))
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row['cells'][name] for name in header)].append(row['record'])
    dupes = [(number, '') for numbers in groups.values() for number in numbers[1:]]
    if dupes:
        issues.append(issue('exact_duplicate', None, dupes, status='suspicious'))
    for order in schema.date_orders:
        broken = []
        for row in rows:
            try:
                a = datetime.strptime(row['cells'][order.start], schema.columns[order.start].date_format)
                b = datetime.strptime(row['cells'][order.end], schema.columns[order.end].date_format)
                if b < a:
                    broken.append((row['record'], row['cells'][order.end]))
            except (ValueError, KeyError, TypeError):
                pass
        if broken:
            issues.append(issue('date_order', order.end, broken))
    return {'rows': len(rows), 'columns': len(header), 'blank_cells': sum(value == '' for row in rows for value in row['cells'].values()), 'exact_duplicates': len(dupes), 'by_column': columns, 'issues': issues}

def validate_operations(header, schema, operations):
    validate_schema(header, schema)
    for op in operations:
        if op.name == 'deduplicate':
            continue
        if op.column not in header:
            raise InputError(f'Unknown operation column {op.column}')
        rule = schema.columns.get(op.column)
        if rule and (rule.protected or rule.kind == 'identifier'):
            raise InputError(f'Protected identifier {op.column} cannot be edited')
        if op.name in ('number',) or op.name == 'fill' and op.strategy == 'median':
            if not rule or rule.kind != 'number':
                raise InputError(f'{op.name} requires numeric column')
        if op.name == 'date' and (not rule or rule.kind != 'date'):
            raise InputError('Date normalization requires date column')
        if op.name == 'category_map':
            if not rule or rule.kind != 'category' or any(value not in rule.categories for value in op.mapping.values()):
                raise InputError('Category mapping conflicts with schema')
        if op.name == 'placeholder' and (not rule or not rule.placeholders):
            raise InputError('No placeholders configured')
        if op.name == 'number' and op.decimal == op.grouping:
            raise InputError('Decimal and grouping separators must differ')

def execute(header, original, schema, operations):
    validate_operations(header, schema, operations)
    rows = [{'record': row['record'], 'cells': row['cells'].copy()} for row in original]
    results = []
    for op in operations:
        changes = []
        if op.name == 'deduplicate':
            seen = set()
            kept = []
            for row in rows:
                key = tuple(row['cells'][name] for name in header)
                if key in seen:
                    changes.append({'record': row['record'], 'before': row['cells'].copy(), 'after': None})
                else:
                    seen.add(key)
                    kept.append(row)
            rows = kept
        else:
            rule = schema.columns.get(op.column)
            valid = []
            if op.name == 'fill' and op.strategy == 'median':
                for row in rows:
                    try:
                        parsed = Decimal(row['cells'][op.column])
                        if parsed.is_finite():
                            valid.append(parsed)
                    except InvalidOperation:
                        pass
                if not valid:
                    raise InputError(f'No valid numeric values for median in {op.column}')
                fill_value = str(median(valid).normalize())
            for row in rows:
                before = row['cells'][op.column]
                after = before
                if op.name == 'trim':
                    after = before.strip()
                elif op.name == 'case':
                    after = getattr(before, op.mode)()
                elif op.name == 'placeholder' and before in rule.placeholders:
                    after = ''
                elif op.name == 'fill' and before == '':
                    after = fill_value if op.strategy == 'median' else op.value
                elif op.name == 'number' and before:
                    grouping = op.grouping or ''
                    pattern = rf'[+-]?(?:\d{{1,3}}(?:{re.escape(grouping)}\d{{3}})+|\d+)(?:{re.escape(op.decimal)}\d+)?' if grouping else rf'[+-]?\d+(?:{re.escape(op.decimal)}\d+)?'
                    if re.fullmatch(pattern, before):
                        after = before.replace(grouping, '') if grouping else before
                        after = after.replace(op.decimal, '.')
                elif op.name == 'date' and before:
                    try:
                        after = datetime.strptime(before, op.date_format).strftime('%Y-%m-%d')
                    except ValueError:
                        pass
                elif op.name == 'category_map':
                    after = op.mapping.get(before, before)
                if after != before:
                    row['cells'][op.column] = after
                    changes.append({'record': row['record'], 'column': op.column, 'before': before, 'after': after})
        results.append({'operation': op.model_dump(), 'count': len(changes), 'examples': changes[:SAMPLE], 'changes': changes})
    return rows, results

def token(review: Review):
    payload = review.model_dump(exclude={'preview_token'}, mode='json', by_alias=True)
    return hmac.new(PREVIEW_SECRET, json.dumps(payload, sort_keys=True, separators=(',', ':')).encode(), hashlib.sha256).hexdigest()

def public_metrics(report):
    return {**report, 'issues': [{**item, 'records': item['records'][:SAMPLE]} for item in report['issues']]}

def export_csv(header, rows, delimiter):
    output = io.StringIO(newline='')
    writer = csv.writer(output, delimiter=delimiter, lineterminator='\n')
    writer.writerow(header)
    for row in rows:
        writer.writerow([row['cells'][name] for name in header])
    return output.getvalue()
