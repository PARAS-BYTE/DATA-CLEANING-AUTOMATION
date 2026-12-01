from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid')

class ParseSettings(StrictModel):
    delimiter: Literal[',', ';', '\t'] = ','

class ColumnRule(StrictModel):
    kind: Literal['text', 'identifier', 'number', 'date', 'category'] = 'text'
    required: bool = False
    unique: bool = False
    protected: bool = False
    pattern: str | None = None
    categories: list[str] | None = None
    minimum: float | None = None
    maximum: float | None = None
    date_format: str | None = None
    placeholders: list[str] = Field(default_factory=list)
    iqr: bool = False

class DateOrder(StrictModel):
    start: str
    end: str

class Schema(StrictModel):
    columns: dict[str, ColumnRule] = Field(default_factory=dict)
    date_orders: list[DateOrder] = Field(default_factory=list)

class Operation(StrictModel):
    name: Literal['trim', 'case', 'placeholder', 'fill', 'number', 'date', 'category_map', 'deduplicate']
    scope: Literal['all'] = 'all'
    column: str | None = None
    mode: Literal['upper', 'lower', 'title'] | None = None
    value: str | None = None
    strategy: Literal['constant', 'median'] | None = None
    decimal: Literal['.', ','] | None = None
    grouping: Literal['.', ',', ' ', ''] | None = None
    date_format: str | None = None
    mapping: dict[str, str] | None = None
    reason: str = ''

    @model_validator(mode='after')
    def compatible(self):
        if self.name == 'deduplicate':
            if self.column is not None:
                raise ValueError('deduplicate has no column')
        elif not self.column:
            raise ValueError('column is required')
        required = {'case': 'mode', 'fill': 'strategy', 'number': 'decimal', 'date': 'date_format', 'category_map': 'mapping'}
        field = required.get(self.name)
        if field and getattr(self, field) is None:
            raise ValueError(f'{field} is required for {self.name}')
        if self.name == 'fill' and self.strategy == 'constant' and self.value is None:
            raise ValueError('constant fill needs value')
        return self

class Plan(StrictModel):
    source: Literal['rules', 'ai', 'fallback']
    message: str = ''
    operations: list[Operation] = Field(default_factory=list, max_length=400)

class Review(StrictModel):
    fingerprint: str
    settings: ParseSettings
    schema_config: Schema = Field(alias='schema')
    operations: list[Operation] = Field(max_length=400)
    plan_source: Literal['rules', 'ai', 'fallback'] = 'rules'
    preview_token: str | None = None
