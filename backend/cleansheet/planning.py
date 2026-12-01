import json
import os
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from .models import Schema, Plan, Operation
from .engine import validate_operations

class PlanningState(TypedDict, total=False):
    header: list[str]
    schema: Schema
    counts: dict
    mode: str
    plan: Plan

def rule_plan(header, schema, counts):
    operations = []
    for name in header:
        rule = schema.columns.get(name)
        if not rule or rule.protected or rule.kind == 'identifier':
            continue
        if rule.kind in ('text', 'category'):
            operations.append(Operation(name='trim', column=name, reason='Remove surrounding spaces'))
        if rule.placeholders:
            operations.append(Operation(name='placeholder', column=name, reason='Convert configured placeholders to blanks'))
        if rule.kind == 'category' and rule.categories:
            mapping = {value.lower(): value for value in rule.categories if value.lower() != value}
            if mapping:
                operations.append(Operation(name='category_map', column=name, mapping=mapping, reason='Map approved category variants'))
    operations.append(Operation(name='deduplicate', reason='Keep the first identical row after earlier edits'))
    return Plan(source='rules', operations=operations)

def generate(header, schema, counts, mode):
    def local(state):
        return {'plan': rule_plan(state['header'], state['schema'], state['counts'])}
    def ai(state):
        if state['mode'] != 'ai':
            return {}
        key = os.getenv('GROQ_API_KEY')
        if not key:
            return {'plan': state['plan'].model_copy(update={'source': 'fallback', 'message': 'Groq key is not configured. Showing local suggestions.'})}
        try:
            from langchain_groq import ChatGroq
            model = ChatGroq(model=os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile'), api_key=key, timeout=20)
            summary = {'columns': {name: {'id': i, 'kind': schema.columns[name].kind if name in schema.columns else 'text', 'missing_count': counts['by_column'][name]['missing'], 'distinct_count': counts['by_column'][name]['distinct']} for i, name in enumerate(header)}, 'issues': [{'kind': item['kind'], 'column': item['column'], 'count': item['count']} for item in counts['issues']]}
            prompt = 'Return only JSON with an operations array. Use only trim(column), placeholder(column), or deduplicate. Suggest only safe changes under the provided schema. No raw values are available. ' + json.dumps(summary)
            raw = model.invoke(prompt).content
            payload = json.loads(raw)
            plan = Plan(source='ai', operations=[Operation.model_validate(item) for item in payload['operations']])
            if any(item.name not in ('trim', 'placeholder', 'deduplicate') for item in plan.operations):
                raise ValueError('AI proposed an operation requiring raw values')
            validate_operations(header, schema, plan.operations)
            return {'plan': plan}
        except Exception:
            return {'plan': state['plan'].model_copy(update={'source': 'fallback', 'message': 'AI suggestions were unavailable or invalid. Showing local suggestions.'})}
    graph = StateGraph(PlanningState)
    graph.add_node('rules', local)
    graph.add_node('optional_ai', ai)
    graph.add_edge(START, 'rules')
    graph.add_edge('rules', 'optional_ai')
    graph.add_edge('optional_ai', END)
    return graph.compile().invoke({'header': header, 'schema': schema, 'counts': counts, 'mode': mode})['plan']
