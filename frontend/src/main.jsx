import React, { useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Upload, Download, RefreshCw, CheckCircle2 } from 'lucide-react'
import './style.css'

const api = import.meta.env.VITE_API_URL || 'http://localhost:8000'
function download(content, name, type) {
  const url = URL.createObjectURL(new Blob([content], { type }))
  const link = document.createElement('a')
  link.href = url
  link.download = name
  link.click()
  URL.revokeObjectURL(url)
}
async function send(path, file, fields) {
  const form = new FormData()
  form.append('file', file)
  Object.entries(fields).forEach(([key, value]) => form.append(key, typeof value === 'string' ? value : JSON.stringify(value)))
  const response = await fetch(`${api}/api/${path}`, { method: 'POST', body: form })
  const result = await response.json()
  if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : JSON.stringify(result.detail))
  return result
}
function OperationEditor({ header, onAdd }) {
  const [name, setName] = useState('trim')
  const [column, setColumn] = useState(header[0])
  const [parameter, setParameter] = useState('')
  const [extra, setExtra] = useState('')
  function add(event) {
    event.preventDefault()
    const operation = { name, column: name === 'deduplicate' ? null : column, reason: 'User selected' }
    if (name === 'case') operation.mode = parameter || 'upper'
    if (name === 'fill') {
      operation.strategy = extra === 'median' ? 'median' : 'constant'
      if (operation.strategy === 'constant') operation.value = parameter
    }
    if (name === 'number') {
      operation.decimal = parameter || '.'
      operation.grouping = extra || ''
    }
    if (name === 'date') operation.date_format = parameter || '%d/%m/%Y'
    if (name === 'category_map') operation.mapping = { [parameter]: extra }
    onAdd(operation)
    setParameter('')
    setExtra('')
  }
  return <form className="row" onSubmit={add}><label>Operation <select value={name} onChange={event => setName(event.target.value)}>{['trim','case','placeholder','fill','number','date','category_map','deduplicate'].map(value => <option key={value}>{value}</option>)}</select></label>{name !== 'deduplicate' && <label>Column <select value={column} onChange={event => setColumn(event.target.value)}>{header.map(value => <option key={value}>{value}</option>)}</select></label>}{['case','fill','number','date','category_map'].includes(name) && <label>{({case:'Case',fill:'Fill value',number:'Decimal separator',date:'Input date format',category_map:'Exact source value'})[name]} {name === 'case' ? <select value={parameter} onChange={event => setParameter(event.target.value)}><option value="">Upper</option><option value="lower">Lower</option><option value="title">Title</option></select> : <input value={parameter} onChange={event => setParameter(event.target.value)}/>}</label>}{['fill','number','category_map'].includes(name) && <label>{({fill:'Strategy',number:'Grouping separator',category_map:'Approved target value'})[name]} {name === 'fill' ? <select value={extra} onChange={event => setExtra(event.target.value)}><option value="">Constant</option><option value="median">Median</option></select> : <input value={extra} onChange={event => setExtra(event.target.value)}/>}</label>}<button type="submit">Add operation</button></form>
}
function App() {
  const [file, setFile] = useState(null)
  const [delimiter, setDelimiter] = useState(',')
  const [profile, setProfile] = useState(null)
  const [schema, setSchema] = useState(null)
  const [mode, setMode] = useState('rules')
  const [plan, setPlan] = useState(null)
  const [selected, setSelected] = useState([])
  const [preview, setPreview] = useState(null)
  const [result, setResult] = useState(null)
  const [filterColumn, setFilterColumn] = useState('all')
  const [filterIssue, setFilterIssue] = useState('all')
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const generation = useRef(0)
  function invalidate(nextFile = file) {
    generation.current += 1
    setBusy('')
    setFile(nextFile)
    setProfile(null)
    setSchema(null)
    setPlan(null)
    setSelected([])
    setPreview(null)
    setResult(null)
    setError('')
  }
  function changeSchema(next) {
    generation.current += 1
    setBusy('')
    setSchema(next)
    setPlan(null)
    setSelected([])
    setPreview(null)
    setResult(null)
  }
  function invalidateReview() {
    generation.current += 1
    setBusy('')
    setPreview(null)
    setResult(null)
  }
  async function task(label, action) {
    const request = ++generation.current
    setBusy(label)
    setError('')
    try {
      const value = await action()
      if (request === generation.current) return value
    } catch (cause) {
      if (request === generation.current) setError(cause.message)
    } finally {
      if (request === generation.current) setBusy('')
    }
  }
  const settings = { delimiter }
  const review = profile && schema ? { fingerprint: profile.fingerprint, settings, schema, operations: selected, plan_source: plan?.source || 'rules' } : null
  const operations = plan?.operations || []
  const visible = (result?.audit.after.issues || preview?.after.issues || profile?.metrics.issues || []).filter(issue => (filterColumn === 'all' || issue.column === filterColumn) && (filterIssue === 'all' || issue.kind === filterIssue))
  return <main>
    <header><div><span className="eyebrow">CSV quality workspace</span><h1>CleanSheet</h1><p>Inspect, review, and apply traceable cleaning changes.</p></div><div className="header-icon"><RefreshCw size={26}/></div></header>
    <section className="card"><h2>Upload and parse</h2><label className="drop" onDragOver={event => event.preventDefault()} onDrop={event => { event.preventDefault(); invalidate(event.dataTransfer.files[0] || null) }}><Upload size={26}/><span>{file ? file.name : 'Drop a CSV here or choose a file'}</span><input type="file" accept=".csv" onChange={event => invalidate(event.target.files[0] || null)}/></label><div className="row"><label>Delimiter <select value={delimiter} onChange={event => { setDelimiter(event.target.value); invalidate() }}><option value=",">Comma</option><option value=";">Semicolon</option><option value={'\t'}>Tab</option></select></label><button disabled={!file || !!busy} onClick={() => task('Profiling', async () => { const data = await send('profile', file, { settings }); setProfile(data); setSchema(data.schema); return data })}>Profile CSV</button></div></section>
    {error && <div className="error" role="alert">{error}</div>}{busy && <p role="status">{busy}…</p>}
    {profile && <section className="card"><h2>Dataset preview</h2><div className="stats"><strong>{profile.metrics.rows}<small>Rows</small></strong><strong>{profile.metrics.columns}<small>Columns</small></strong><strong>{profile.metrics.blank_cells}<small>Blank cells</small></strong><strong>{profile.metrics.exact_duplicates}<small>Exact duplicates</small></strong></div><div className="table-wrap"><table><thead><tr><th>Record</th>{profile.header.map(name => <th key={name}>{name}</th>)}</tr></thead><tbody>{profile.preview.map(row => <tr key={row.record}><td>{row.record}</td>{profile.header.map(name => <td key={name}>{row.cells[name]}</td>)}</tr>)}</tbody></table></div><p className="muted">Record numbers count logical CSV records, including the header. Blank records are skipped.</p></section>}
    {schema && <section className="card"><h2>Column rules</h2><p className="muted">Student Records preset loaded. Edit any rule before planning.</p><div className="rules">{profile.header.map(name => { const rule = schema.columns[name] || { kind: 'text' }; const edit = patch => changeSchema({ ...schema, columns: { ...schema.columns, [name]: { ...rule, ...patch } } }); return <div className="rule" key={name}><strong>{name}</strong><label>Type <select value={rule.kind} onChange={e => edit({ kind: e.target.value })}>{['text','identifier','number','date','category'].map(kind => <option key={kind}>{kind}</option>)}</select></label><label><input type="checkbox" checked={!!rule.required} onChange={e => edit({ required: e.target.checked })}/> Required</label><label><input type="checkbox" checked={!!rule.unique} onChange={e => edit({ unique: e.target.checked })}/> Unique</label><label><input type="checkbox" checked={!!rule.protected} onChange={e => edit({ protected: e.target.checked })}/> Protected</label><label>Placeholders <input value={(rule.placeholders || []).join(', ')} onChange={e => edit({ placeholders: e.target.value.split(',').map(v => v.trim()).filter(Boolean) })}/></label>{rule.kind === 'number' && <><label>Min <input type="number" value={rule.minimum ?? ''} onChange={e => edit({ minimum: e.target.value === '' ? null : Number(e.target.value) })}/></label><label>Max <input type="number" value={rule.maximum ?? ''} onChange={e => edit({ maximum: e.target.value === '' ? null : Number(e.target.value) })}/></label><label><input type="checkbox" checked={!!rule.iqr} onChange={e => edit({ iqr: e.target.checked })}/> IQR check</label></>}{rule.kind === 'date' && <label>Date format <input value={rule.date_format || ''} onChange={e => edit({ date_format: e.target.value || null })}/></label>}{rule.kind === 'category' && <label>Allowed categories <input value={(rule.categories || []).join(', ')} onChange={e => edit({ categories: e.target.value.split(',').map(v => v.trim()).filter(Boolean) })}/></label>}{rule.kind === 'identifier' && <label>ID regex <input value={rule.pattern || ''} onChange={e => edit({ pattern: e.target.value || null })}/></label>}</div> })}</div><div className="row"><label>Planning mode <select value={mode} onChange={e => { invalidateReview(); setMode(e.target.value); setPlan(null) }}><option value="rules">Rule based</option><option value="ai">AI assisted</option></select></label><button disabled={!!busy} onClick={() => task('Planning', async () => { const data = await send('plan', file, { review, mode }); setPlan(data); setSelected(data.operations); setPreview(null); setResult(null) })}>Generate plan</button></div></section>}
    {plan && <section className="card"><h2>Review operations</h2><p role="status">Source: {plan.source}. {plan.message}</p>{operations.length === 0 && <p>No operations suggested. You can still preview and apply.</p>}{operations.map((op, i) => <label className="operation" key={i}><input type="checkbox" checked={selected.includes(op)} onChange={e => { invalidateReview(); setSelected(e.target.checked ? [...selected, op].sort((a,b) => operations.indexOf(a)-operations.indexOf(b)) : selected.filter(item => item !== op)) }}/><span><strong>{op.name} {op.column || 'rows'}</strong><small>{op.reason} · {JSON.stringify(Object.fromEntries(Object.entries(op).filter(([key,value]) => !['name','column','reason'].includes(key) && value !== null)))}</small></span></label>)}<OperationEditor header={profile.header} onAdd={op => { invalidateReview(); setPlan({ ...plan, operations: [...operations, op] }); setSelected([...selected, op]) }}/><div className="row"><button disabled={!!busy} onClick={() => task('Previewing', async () => { const data = await send('preview', file, { review }); setPreview(data); setResult(null) })}>Preview selected changes</button><button className="primary" disabled={!preview || !!busy} onClick={() => task('Applying', async () => { const data = await send('apply', file, { review: { ...review, preview_token: preview.preview_token } }); setResult(data) })}>Apply approved plan</button></div></section>}
    {preview && <section className="card"><h2>Change preview</h2><div className="stats"><strong>{preview.before.rows}<small>Before rows</small></strong><strong>{preview.after.rows}<small>After rows</small></strong><strong>{preview.before.blank_cells}<small>Before blanks</small></strong><strong>{preview.after.blank_cells}<small>After blanks</small></strong></div>{preview.operations.map((item,i) => <div className="impact" key={i}><strong>{item.operation.name} · {item.count} {item.operation.name === 'deduplicate' ? 'removed' : 'edited'}</strong><pre>{JSON.stringify(item.examples, null, 2)}</pre></div>)}</section>}
    {result && <section className="card success"><h2><CheckCircle2 size={22}/> Applied and verified</h2><p>{result.audit.retained_records.length} rows retained. {result.audit.unresolved_issue_count} unresolved issue references.</p><div className="row"><button onClick={() => download(result.csv, 'cleaned.csv', 'text/csv;charset=utf-8')}><Download size={16}/> Cleaned CSV</button><button onClick={() => download(JSON.stringify(result.audit, null, 2), 'audit.json', 'application/json')}><Download size={16}/> Audit JSON</button><button onClick={() => download(result.issues_csv, 'unresolved.csv', 'text/csv;charset=utf-8')}><Download size={16}/> Unresolved CSV</button></div></section>}
    {profile && <section className="card"><h2>Issue explorer</h2><div className="row"><label>Column <select value={filterColumn} onChange={e => setFilterColumn(e.target.value)}><option value="all">All</option>{profile.header.map(name => <option key={name}>{name}</option>)}</select></label><label>Issue <select value={filterIssue} onChange={e => setFilterIssue(e.target.value)}><option value="all">All</option>{[...new Set((result?.audit.after.issues || preview?.after.issues || profile.metrics.issues).map(item => item.kind))].map(name => <option key={name}>{name}</option>)}</select></label></div>{visible.length === 0 ? <p>No matching issues.</p> : visible.map((item,i) => <div className="issue" key={i}><strong>{item.kind} · {item.column || 'rows'} · {item.count}</strong><span>{item.status} {item.detail}</span><small>Records: {item.examples.map(example => example[0]).join(', ')}</small>{item.comparison && <pre>{JSON.stringify(item.comparison, null, 2)}</pre>}</div>)}</section>}
  </main>
}
createRoot(document.getElementById('root')).render(<App/>)
