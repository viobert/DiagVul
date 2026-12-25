from __future__ import annotations

import pytest

from diagvul.collection.schema import (
    FUNCTION_PAIR_FIELDS,
    FunctionPair,
)


def _pair(**overrides: object) -> FunctionPair:
    values = {
        "id": 0,
        "source_id": f"fresh_cve/CVE-2025-1234@{'a' * 40}:src/a.c:read_value",
        "split": "all",
        "project": "https://github.com/example/project.git",
        "cwe_id": (),
        "code": "int read_value(int *p) {\n    return *p;\n}",
        "fixed_code": "int read_value(int *p) {\n    return p ? *p : -1;\n}",
        "lines": (2,),
        "description": "A null pointer can be dereferenced.",
        "label": True,
    }
    values.update(overrides)
    return FunctionPair(**values)


def test_function_pair_writes_exact_ten_fields_in_contract_order() -> None:
    row = _pair().to_dict()
    assert tuple(row) == FUNCTION_PAIR_FIELDS
    assert len(row) == 10
    assert row["cwe_id"] == []


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"code": "same", "fixed_code": "same"}, "must differ"),
        ({"lines": (3, 2)}, "sorted"),
        ({"lines": (4,)}, "exceeds code length"),
        ({"cwe_id": ("CWE-noinfo",)}, "Invalid CWE"),
        ({"label": False}, "label: true"),
        ({"split": "dev"}, "Unsupported split"),
    ],
)
def test_function_pair_rejects_invalid_values(
    overrides: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _pair(**overrides)


@pytest.mark.parametrize("field,value,message", [
    ("unexpected", 1, "exactly ten fields"),
    ("id", -1, "id"),
])
def test_from_mapping_rejects_invalid_final_row(field, value, message) -> None:
    row = _pair().to_dict()
    row[field] = value
    with pytest.raises(ValueError, match=message):
        FunctionPair.from_mapping(row)
