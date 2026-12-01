import json
import sys
from pathlib import Path
from time import perf_counter
from cleansheet.engine import parse, preset, metrics, execute, export_csv
from cleansheet.models import ParseSettings, Schema
from cleansheet.planning import generate

root = Path(__file__).resolve().parent.parent
raw = (root / 'data/student_records.csv').read_bytes()
header, rows = parse(raw, 'student_records.csv', ParseSettings())
schema = Schema.model_validate(preset(header))
plan = generate(header, schema, metrics(header, rows, schema), 'rules')
started = perf_counter()
output, results = execute(header, rows, schema, plan.operations)
output_csv = export_csv(header, output, ',')
repeat, _ = execute(header, rows, schema, plan.operations)
expected = (root / 'data/expected.csv').read_text()
expected_header, expected_rows = parse(expected.encode(), 'expected.csv', ParseSettings())
expected_by_record = dict(zip([2, 3, 4, 6, 7], [row['cells'] for row in expected_rows]))
actual_by_record = {row['record']: row['cells'] for row in output}
wrong_cells = [(record, name) for record, cells in actual_by_record.items() for name in header if record in expected_by_record and cells[name] != expected_by_record[record][name]]
wrong_removals = sorted(set(actual_by_record) ^ set(expected_by_record))
expected_issues = json.loads((root / 'data/expected_issues.json').read_text())['issues']
actual_issues = {f"{item['kind']}:{item['column']}:{record}" for item in metrics(header, output, schema)['issues'] for record, _ in item['records']}
report = {'expected_fixes_achieved': output_csv == expected, 'missed_fixes': len(wrong_cells), 'unintended_cell_edits_or_removals': len(wrong_cells) + len(wrong_removals), 'expected_issues_flagged': {name: name in actual_issues for name in expected_issues}, 'retained_source_records': [row['record'] for row in output], 'runtime_seconds': round(perf_counter() - started, 4), 'repeat_deterministic': output == repeat}
print(json.dumps(report, indent=2))
sys.exit(0 if report['expected_fixes_achieved'] and all(report['expected_issues_flagged'].values()) and report['repeat_deterministic'] else 1)
