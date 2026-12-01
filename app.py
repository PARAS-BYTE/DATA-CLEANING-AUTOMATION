"""Streamlit entry point for CleanSheet's reviewed CSV cleaning workflow."""

import json
import os

import streamlit as st

from backend.cleansheet.engine import (
    InputError,
    execute,
    export_csv,
    fingerprint,
    metrics,
    parse,
    preset,
    token,
    validate_schema,
)
from backend.cleansheet.models import ColumnRule, DateOrder, Operation, ParseSettings, Review, Schema
from backend.cleansheet.planning import generate

st.set_page_config(page_title="CleanSheet", page_icon="🧹", layout="wide")
st.title("CleanSheet")
st.caption("Profile, review, and apply traceable CSV cleaning changes.")


def configure_groq():
    """Streamlit Community Cloud supplies app secrets through st.secrets."""
    try:
        secrets = st.secrets.to_dict()
    except (FileNotFoundError, KeyError):
        secrets = {}
    for name in ("GROQ_API_KEY", "GROQ_MODEL"):
        if secrets.get(name):
            os.environ[name] = str(secrets[name])


def schema_editor(header, source, source_key):
    columns = {}
    st.subheader("Configure schema")
    st.caption("Student Records rules are prefilled for the demo. Adjust them for your own data.")
    for name in header:
        base = source.columns[name]
        with st.expander(name, expanded=False):
            kind = st.selectbox("Type", ["text", "identifier", "number", "date", "category"], index=["text", "identifier", "number", "date", "category"].index(base.kind), key=f"kind_{source_key}_{name}")
            first, second, third = st.columns(3)
            required = first.checkbox("Required", value=base.required, key=f"required_{source_key}_{name}")
            unique = second.checkbox("Unique", value=base.unique, key=f"unique_{source_key}_{name}")
            protected = third.checkbox("Protected", value=base.protected, key=f"protected_{source_key}_{name}")
            placeholders = st.text_input("Exact placeholders, comma separated", value=", ".join(base.placeholders), key=f"placeholders_{source_key}_{name}")
            values = dict(kind=kind, required=required, unique=unique, protected=protected, placeholders=[item.strip() for item in placeholders.split(",") if item.strip()])
            if kind == "identifier":
                values["pattern"] = st.text_input("ID pattern (regular expression)", value=base.pattern or "", key=f"pattern_{source_key}_{name}") or None
            if kind == "number":
                left, right = st.columns(2)
                minimum = left.text_input("Minimum, optional", value="" if base.minimum is None else str(base.minimum), key=f"minimum_{source_key}_{name}")
                maximum = right.text_input("Maximum, optional", value="" if base.maximum is None else str(base.maximum), key=f"maximum_{source_key}_{name}")
                values.update(minimum=float(minimum) if minimum else None, maximum=float(maximum) if maximum else None)
                values["iqr"] = st.checkbox("Check IQR outliers", value=base.iqr, key=f"iqr_{source_key}_{name}")
            if kind == "date":
                values["date_format"] = st.text_input("Input date format, such as %d/%m/%Y", value=base.date_format or "", key=f"format_{source_key}_{name}") or None
            if kind == "category":
                categories = st.text_input("Allowed categories, comma separated", value=", ".join(base.categories or []), key=f"categories_{source_key}_{name}")
                values["categories"] = [item.strip() for item in categories.split(",") if item.strip()]
            columns[name] = ColumnRule.model_validate(values)
    dates = [name for name in header if columns[name].kind == "date"]
    orders = []
    if len(dates) >= 2:
        check = st.checkbox("Check date order", value=bool(source.date_orders), key=f"date_order_{source_key}")
        if check:
            left, right = st.columns(2)
            default_start = source.date_orders[0].start if source.date_orders else dates[0]
            default_end = source.date_orders[0].end if source.date_orders else dates[1]
            start = left.selectbox("Start date column", dates, index=dates.index(default_start) if default_start in dates else 0)
            end = right.selectbox("End date column", dates, index=dates.index(default_end) if default_end in dates else 1)
            if start != end:
                orders.append(DateOrder(start=start, end=end))
    return Schema(columns=columns, date_orders=orders)


def add_operation(header):
    with st.expander("Add an operation manually"):
        with st.form("manual_operation", clear_on_submit=True):
            name = st.selectbox("Operation", ["trim", "case", "placeholder", "fill", "number", "date", "category_map", "deduplicate"])
            column = st.selectbox("Target column", header)
            parameter = st.text_input("Mode, value, date format, decimal separator, or source category")
            extra = st.text_input("Fill strategy, grouping separator, or target category")
            submitted = st.form_submit_button("Add to review")
            if submitted:
                values = {"name": name, "column": None if name == "deduplicate" else column, "reason": "User selected"}
                if name == "case":
                    values["mode"] = parameter or "upper"
                elif name == "fill":
                    values["strategy"] = extra or "constant"
                    if values["strategy"] == "constant":
                        values["value"] = parameter
                elif name == "number":
                    values.update(decimal=parameter or ".", grouping=extra)
                elif name == "date":
                    values["date_format"] = parameter or "%d/%m/%Y"
                elif name == "category_map":
                    values["mapping"] = {parameter: extra}
                try:
                    operation = Operation.model_validate(values)
                    st.session_state["extra_operations"] = st.session_state.get("extra_operations", []) + [operation]
                    st.session_state.pop("preview", None)
                    st.session_state.pop("result", None)
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))


def summary(report):
    first, second, third, fourth = st.columns(4)
    first.metric("Rows", report["rows"])
    second.metric("Columns", report["columns"])
    third.metric("Blank cells", report["blank_cells"])
    fourth.metric("Exact duplicates", report["exact_duplicates"])


def issue_explorer(report):
    st.subheader("Issue explorer")
    issues = report["issues"]
    columns = sorted({item["column"] for item in issues if item["column"]})
    kinds = sorted({item["kind"] for item in issues})
    left, right = st.columns(2)
    chosen_column = left.selectbox("Filter column", ["All"] + columns)
    chosen_kind = right.selectbox("Filter issue", ["All"] + kinds)
    visible = [item for item in issues if (chosen_column == "All" or item["column"] == chosen_column) and (chosen_kind == "All" or item["kind"] == chosen_kind)]
    if not visible:
        st.info("No matching issues.")
    for item in visible:
        with st.expander(f"{item['kind']} · {item['column'] or 'rows'} · {item['count']} affected"):
            st.write(f"Status: {item['status']}. {item['detail']}")
            st.write("Source records and values", item["examples"])
            if item.get("comparison"):
                st.write("Repeated key records", item["comparison"])


configure_groq()
uploaded = st.file_uploader("Upload a CSV file", type="csv")
delimiter_name = st.selectbox("Delimiter", ["Comma", "Semicolon", "Tab"])
settings = ParseSettings(delimiter={"Comma": ",", "Semicolon": ";", "Tab": "\t"}[delimiter_name])
if uploaded is None:
    st.info("Upload a CSV to begin. Try data/student_records.csv from the repository.")
    st.stop()

raw = uploaded.getvalue()
source_key = (fingerprint(raw), settings.delimiter)
if st.session_state.get("source_key") != source_key:
    for name in ("plan", "plan_signature", "plan_mode", "extra_operations", "preview", "result"):
        st.session_state.pop(name, None)
    st.session_state["source_key"] = source_key
try:
    header, rows = parse(raw, uploaded.name, settings)
    initial_schema = Schema.model_validate(preset(header))
    schema = schema_editor(header, initial_schema, source_key)
    validate_schema(header, schema)
    before = metrics(header, rows, schema)
except (InputError, ValueError) as error:
    st.error(str(error))
    st.stop()

st.subheader("Dataset preview")
summary(before)
st.dataframe([{"record": row["record"], **row["cells"]} for row in rows[:5]], hide_index=True)
st.caption("Record numbers count logical CSV records, including the header. Blank records are skipped.")

base_review = Review(fingerprint=fingerprint(raw), settings=settings, schema=schema, operations=[], plan_source="rules")
signature = token(base_review)
mode = st.radio("Planning mode", ["Rule based", "AI assisted"], horizontal=True)
if st.button("Generate plan", type="primary"):
    proposal = generate(header, schema, before, "ai" if mode == "AI assisted" else "rules")
    st.session_state["plan"] = proposal
    st.session_state["plan_signature"] = signature
    st.session_state["plan_mode"] = mode
    st.session_state["extra_operations"] = []
    st.session_state.pop("preview", None)
    st.session_state.pop("result", None)
proposal = st.session_state.get("plan")
if proposal and (st.session_state.get("plan_signature") != signature or st.session_state.get("plan_mode") != mode):
    st.warning("Schema or planning mode changed. Generate a new plan before previewing.")
    st.stop()
if proposal:
    st.subheader("Review operations")
    st.write(f"Plan source: **{proposal.source}**. {proposal.message}")
    candidate = proposal.operations + st.session_state.get("extra_operations", [])
    selected = []
    for index, operation in enumerate(candidate):
        if st.checkbox(f"{operation.name} · {operation.column or 'rows'} · {operation.reason}", value=True, key=f"operation_{signature}_{index}"):
            selected.append(operation)
        with st.expander(f"Parameters and impact for operation {index + 1}"):
            st.json(operation.model_dump(mode="json"))
    add_operation(header)
    review = Review(fingerprint=fingerprint(raw), settings=settings, schema=schema, operations=selected, plan_source=proposal.source)
    review_token = token(review)
    if st.button("Preview selected changes"):
        try:
            updated, impacts = execute(header, rows, schema, selected)
            st.session_state["preview"] = {"token": review_token, "rows": updated, "impacts": impacts}
            st.session_state.pop("result", None)
        except InputError as error:
            st.error(str(error))
    preview = st.session_state.get("preview")
    if preview and preview["token"] != review_token:
        st.warning("Selections changed. Preview again before applying.")
        preview = None
    if preview:
        st.subheader("Preview and approve")
        after_schema = schema.model_copy(deep=True)
        for operation in selected:
            if operation.name == "date":
                after_schema.columns[operation.column].date_format = "%Y-%m-%d"
        after = metrics(header, preview["rows"], after_schema)
        st.write("Before")
        summary(before)
        st.write("After")
        summary(after)
        for impact in preview["impacts"]:
            st.write(f"**{impact['operation']['name']}** · {impact['count']} {'removed' if impact['operation']['name'] == 'deduplicate' else 'edited'}")
            if impact["examples"]:
                st.json(impact["examples"])
        if st.button("Apply approved plan", type="primary"):
            updated, impacts = execute(header, rows, schema, selected)
            after = metrics(header, updated, after_schema)
            original = {row["record"]: row["cells"] for row in rows}
            retained = {row["record"] for row in updated}
            removed = [row["record"] for row in rows if row["record"] not in retained]
            protected = [name for name, rule in schema.columns.items() if rule.protected or rule.kind == "identifier"]
            if len(rows) - len(updated) != len(removed) or any(row["cells"][name] != original[row["record"]][name] for row in updated for name in protected):
                st.error("Output reconciliation failed.")
                st.stop()
            audit = {"fingerprint": fingerprint(raw), "settings": settings.model_dump(), "schema": schema.model_dump(), "plan_source": proposal.source, "before": before, "after": after, "operations": impacts, "retained_records": [row["record"] for row in updated], "removed_records": removed, "unresolved_issue_count": sum(item["count"] for item in after["issues"])}
            issue_fields = ["kind", "column", "record", "value", "detail"]
            issue_rows = [{"cells": dict(zip(issue_fields, [item["kind"], item["column"] or "", str(number), value, item["detail"]]))} for item in after["issues"] for number, value in item["records"]]
            st.session_state["result"] = {"token": review_token, "csv": export_csv(header, updated, settings.delimiter), "audit": audit, "issues_csv": export_csv(issue_fields, issue_rows, ","), "after": after}
    result = st.session_state.get("result")
    if result and result["token"] == review_token:
        st.success("Applied and verified. Download the outputs below.")
        st.download_button("Download cleaned CSV", result["csv"], "cleaned.csv", "text/csv")
        st.download_button("Download audit JSON", json.dumps(result["audit"], indent=2), "audit.json", "application/json")
        st.download_button("Download unresolved issues CSV", result["issues_csv"], "unresolved.csv", "text/csv")
        issue_explorer(result["after"])
    elif preview:
        issue_explorer(after)
    else:
        issue_explorer(before)
else:
    issue_explorer(before)
