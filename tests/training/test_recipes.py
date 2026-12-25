import copy
import hashlib
import json
from pathlib import Path

import pytest
from datasets import Dataset, DatasetDict
from diagvul.training import recipes as r


def row(label=True, row_id=1):
    issue = {"issue_id": "issue-1", "primary_lines": [2], "supporting_lines": [1],
             "line_localization": [{"line": 1, "role": "context", "reason": "context"},
                                   {"line": 2, "role": "sink", "reason": "sink"}],
             "cwe_id": ["CWE-787", "CWE-119"], "cwe_evidence_summary": "bounds", "reason_summary": "unsafe"}
    return {"id": row_id, "code": "int f() {\n return 1;\n}", "label": label,
            "source_id": "official", "source_split": "train", "split": "train", "project": "demo",
            "info_vul": [issue, copy.deepcopy(issue)] if label else [],
            "info_nonvul": []}


def build(recipe, value=None, split="train"):
    return r.build_record(value or row(), recipe=recipe, system="system", user="{code}" if recipe == "binary" else "{line_numbered_code}", split=split, source_index=0)


def test_target_recipes_preserve_experiment_distinctions():
    rich, lineage = build("rich")
    target = json.loads(rich["messages"][-1]["content"])
    assert len(target["issues"]) == 2
    assert target["issues"][0]["lines"] == [2, 1]
    assert [v["line"] for v in target["issues"][0]["line_evidence"]] == [2, 1]
    assert target["issues"][0]["cwe"]["ids"] == ["CWE-787", "CWE-119"]
    schema, lineage = build("schema")
    assert json.loads(schema["messages"][-1]["content"]) == {"vulnerability": "VUL", "issues": [{"lines": [2, 1], "cwe": ["CWE-787"]}]}
    assert lineage["discarded_issue_count"] == 1
    binary, _ = build("binary")
    assert binary["messages"][-1]["content"] == "VUL"
    assert binary["messages"][1]["content"] == row()["code"]


@pytest.mark.parametrize("recipe", ["rich", "schema", "binary"])
def test_novul_target_and_forbidden_test_split(recipe):
    record, _ = build(recipe, row(False))
    assert record["messages"][-1]["content"] == {"rich": '{"vulnerability":"NOVUL","nonvul_evidence":[]}', "schema": '{"vulnerability":"NOVUL","issues":[]}', "binary": 'NOVUL'}[recipe]
    with pytest.raises(r.ContractError):
        build(recipe, split="test")


@pytest.mark.parametrize("mutation", [
    lambda v: v.update(label=1),
    lambda v: v.update(split="valid"),
    lambda v: v["info_vul"][0].update(primary_lines=[True]),
    lambda v: v["info_vul"][0].update(supporting_lines=[2]),
    lambda v: v["info_vul"][0].update(cwe_id=["CWE-0"]),
    lambda v: v["info_vul"][0]["line_localization"].pop(),
])
def test_invalid_contracts_stop(mutation):
    value=row(); mutation(value)
    with pytest.raises(r.ContractError):
        build("schema", value)


def prepared(tmp_path, recipe="schema"):
    source = tmp_path / "source"
    DatasetDict({"train": Dataset.from_list([row(), row(False, 2)])}).save_to_disk(source)
    lock=tmp_path/"source.json"; r.freeze_source(source, lock)
    system=tmp_path/"system.txt"; system.write_text("system\n")
    user=tmp_path/"user.txt"; user.write_text("{line_numbered_code}\n")
    out=tmp_path/"prepared"
    args=dict(dataset_path=source, source_manifest=lock, source_manifest_sha256=r.sha256(lock), split="train", recipe=recipe,
              system_prompt=system, system_prompt_sha256=r.sha256(system), user_prompt=user, user_prompt_sha256=r.sha256(user), output_dir=out)
    r.prepare_recipe(**args)
    return out, args


def test_prepare_binds_source_and_rejects_overwrite(tmp_path):
    out, args=prepared(tmp_path)
    assert r.validate_recipe_manifest(out/"manifest.json")["rows"] == 2
    with pytest.raises(r.ContractError): r.prepare_recipe(**args)
    (out/"samples.jsonl").write_text("changed")
    with pytest.raises(r.ContractError, match="SHA-256"): r.validate_recipe_manifest(out/"manifest.json")


def test_changed_source_refuses_new_preparation(tmp_path):
    out, args=prepared(tmp_path)
    (args["dataset_path"]/"dataset_dict.json").write_text("{}")
    args["output_dir"]=tmp_path/"changed"
    with pytest.raises(r.ContractError, match="SHA-256"): r.prepare_recipe(**args)
    assert not args["output_dir"].exists()


def test_binary_requires_inference_prompt_equality(tmp_path):
    out, args=prepared(tmp_path)
    args.update(recipe="binary", output_dir=tmp_path/"binary")
    args["user_prompt"].write_text("{code}\n")
    args["user_prompt_sha256"]=r.sha256(args["user_prompt"])
    with pytest.raises(r.ContractError, match="inference prompt"): r.prepare_recipe(**args)
    prompt=tmp_path/"inference.yaml"
    prompt.write_text('- role: system\n  content: system\n- role: user\n  content: "{{code}}"\n')
    args.update(inference_prompt=prompt, inference_prompt_sha256=r.sha256(prompt))
    r.prepare_recipe(**args)
    assert r.verify_pairing(out/"manifest.json", args["output_dir"]/"manifest.json")["rows"] == 2


@pytest.mark.parametrize("recipe", ["rich", "schema"])
def test_shared_line_keeps_roles_without_repeating_ranked_locations(recipe):
    value = row()
    issue = value["info_vul"][0]
    issue["supporting_lines"].append(2)
    issue["line_localization"].append({"line": 2, "role": "context", "reason": "Also context."})
    before = copy.deepcopy(value)
    record, _ = build(recipe, value)
    converted = json.loads(record["messages"][-1]["content"])["issues"][0]
    assert converted["lines"] == [2, 1]
    assert value == before
    if recipe == "rich":
        assert [(item["line"], item["role"]) for item in converted["line_evidence"]] == [
            (2, "sink"), (2, "context"), (1, "context")]
    issue["line_localization"][-1]["role"] = "sink"
    with pytest.raises(r.ContractError, match="repeats a line and role"):
        build(recipe, value)
