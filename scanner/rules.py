"""Config-driven rule engine.

A scan is a list of conditions combined with AND (default) or OR:

    - name: Oversold in uptrend
      mode: history            # history | snapshot | any
      logic: all               # all (AND) | any (OR)
      weight: 2
      conditions:
        - {field: rsi_14, op: "<", value: 30}
        - {field: close, op: ">", ref: sma_200}           # compare to another column
        - {field: volume, op: ">", ref: avg_volume_20, mult: 1.5}
        - {field: sma_50, op: crosses_above, ref: sma_200}
"""
from __future__ import annotations

import operator
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import pandas as pd
import yaml

OPS = {
    "<": operator.lt, "<=": operator.le, ">": operator.gt,
    ">=": operator.ge, "==": operator.eq, "!=": operator.ne,
}
CROSS_OPS = {"crosses_above", "crosses_below"}


@dataclass
class Condition:
    field: str
    op: str
    value: Optional[Union[float, str]] = None  # number or "$param_name"
    ref: Optional[str] = None
    mult: float = 1.0

    def required_columns(self) -> set:
        cols = {self.field}
        if self.ref:
            cols.add(self.ref)
        if self.op in CROSS_OPS:
            cols |= {f"{c}__prev" for c in list(cols)}
        return cols

    def resolved_value(self, params: Optional[dict] = None) -> Optional[float]:
        if isinstance(self.value, str) and self.value.startswith("$"):
            key = self.value[1:]
            if not params or key not in params:
                raise KeyError(f"Parameter '{key}' is not defined")
            return float(params[key])
        return None if self.value is None else float(self.value)

    def _rhs(self, df: pd.DataFrame, params: Optional[dict] = None, prev: bool = False):
        if self.ref:
            col = f"{self.ref}__prev" if prev else self.ref
            return df[col] * self.mult
        return self.resolved_value(params) * self.mult

    def evaluate(self, df: pd.DataFrame, params: Optional[dict] = None) -> pd.Series:
        lhs = df[self.field]
        if self.op in CROSS_OPS:
            lhs_prev = df[f"{self.field}__prev"]
            rhs, rhs_prev = self._rhs(df, params), self._rhs(df, params, prev=True)
            if self.op == "crosses_above":
                res = (lhs > rhs) & (lhs_prev <= rhs_prev)
            else:
                res = (lhs < rhs) & (lhs_prev >= rhs_prev)
        else:
            res = OPS[self.op](lhs, self._rhs(df, params))
        return res.fillna(False).astype(bool)

    def describe(self, params: Optional[dict] = None) -> str:
        if self.ref:
            rhs = self.ref
        elif isinstance(self.value, str):
            rhs = f"{self.value[1:]} ({params[self.value[1:]]:g})" if params and self.value[1:] in params else self.value
        else:
            rhs = f"{self.value:g}"
        if self.mult != 1.0:
            rhs = f"{self.mult:g} × {rhs}"
        return f"{self.field} {self.op.replace('_', ' ')} {rhs}"


@dataclass
class Scan:
    name: str
    conditions: List[Condition]
    description: str = ""
    mode: str = "any"
    logic: str = "all"
    weight: float = 1.0
    signal: str = "neutral"  # bullish | bearish | neutral
    tags: List[str] = field(default_factory=list)
    enabled: bool = True  # selected by default in the UI

    def required_columns(self) -> set:
        cols = set()
        for c in self.conditions:
            cols |= c.required_columns()
        return cols

    def applies_to(self, mode: str) -> bool:
        return self.mode in ("any", mode)

    def missing_columns(self, df: pd.DataFrame) -> List[str]:
        return sorted(c for c in self.required_columns() if c not in df.columns)

    def evaluate(self, df: pd.DataFrame, params: Optional[dict] = None) -> pd.Series:
        results = [c.evaluate(df, params) for c in self.conditions]
        combined = results[0]
        for r in results[1:]:
            combined = (combined & r) if self.logic == "all" else (combined | r)
        return combined


def _validate(raw: dict) -> None:
    if "name" not in raw or not raw.get("conditions"):
        raise ValueError(f"Scan needs 'name' and 'conditions': {raw}")
    for c in raw["conditions"]:
        op = c.get("op")
        if op not in OPS and op not in CROSS_OPS:
            raise ValueError(f"Unknown op '{op}' in scan '{raw['name']}'")
        if c.get("ref") is None and c.get("value") is None:
            raise ValueError(f"Condition needs 'value' or 'ref' in scan '{raw['name']}'")


def parse_scans(data: list) -> List[Scan]:
    scans = []
    for raw in data:
        _validate(raw)
        conds = [Condition(**c) for c in raw["conditions"]]
        scans.append(Scan(
            name=raw["name"], conditions=conds,
            description=raw.get("description", ""), mode=raw.get("mode", "any"),
            logic=raw.get("logic", "all"), weight=float(raw.get("weight", 1)),
            signal=raw.get("signal", "neutral"), tags=raw.get("tags", []),
            enabled=bool(raw.get("enabled", True)),
        ))
    return scans


def load_config(path: Union[str, Path]) -> tuple:
    """Return (scans, params) from a YAML config file."""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return parse_scans(data.get("scans", [])), dict(data.get("params", {}) or {})


def load_scans(path: Union[str, Path]) -> List[Scan]:
    return load_config(path)[0]
