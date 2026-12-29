"""Run the DiagVul annotation graph on labeled functions."""
import argparse
import asyncio
import json
from pathlib import Path

from agent.config import load_annotate_config, resolve_default_annotate_config
from agent.cwe import build_cwe_index, build_traversal_artifacts, check_cwe_index
from agent.cwe.traversal_runtime import CweGraph
from agent.graph import build_annotation_workflow_graph
from agent.llm.providers import ProviderRegistry
from agent.llm.runtime import AnnotationWorkflowRuntime
from agent.resources import resource_path


def build_index(xml, method):
    root = Path("cwe_data/cwe_4.20")
    if method == "traversal":
        build_traversal_artifacts(xml_path=xml, output_dir=root / "traversal")
    else:
        build_cwe_index(
            xml_path=xml,
            output_dir=root / "retrieval",
            config_path=resource_path("configs/cwe/retrieval.yaml"),
            model_catalog_path=resource_path("configs/models.yaml"),
        )


async def annotate(source, output, config):
    cwe = config.cwe
    graph = None
    if cwe.method == "traversal":
        graph = CweGraph.load(cwe.artifacts_dir, view_id=cwe.view_id, expected_version=cwe.version)
    else:
        check_cwe_index(cwe.artifacts_dir)
    runtime = AnnotationWorkflowRuntime(
        config=config, providers=ProviderRegistry(config), cwe_graph=graph
    )
    try:
        workflow = build_annotation_workflow_graph(runtime=runtime, cwe_index_path=cwe.metadata_path)
        with source.open(encoding="utf-8") as rows, output.open("x", encoding="utf-8") as results:
            for line in rows:
                sample = json.loads(line)
                if not isinstance(sample.get("label"), bool) or not sample.get("code") or "id" not in sample:
                    raise ValueError("Each record requires id, code and a Boolean label.")
                state = await workflow.ainvoke({"sample": sample, "workflow_mode": "full"})
                result = {
                    "id": sample["id"],
                    "status": state["execution"],
                    "decision": state.get("decision"),
                    "stop_node": state.get("stop_node"),
                    "annotation": (state.get("annotation_summary") or {}).get("structured_response"),
                }
                results.write(json.dumps(result, ensure_ascii=False) + "\n")
    finally:
        await runtime.aclose()


def main():
    parser = argparse.ArgumentParser(prog="python -m agent", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="Build the CWE 4.20 index.")
    index.add_argument("xml", type=Path)
    index.add_argument("--method", choices=("retrieval", "traversal"), default="retrieval")
    run = commands.add_parser("annotate", help="Annotate labeled JSONL records.")
    run.add_argument("input", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--config", type=Path, default=resolve_default_annotate_config())
    args = parser.parse_args()
    if args.command == "index":
        build_index(args.xml, args.method)
    else:
        config = load_annotate_config(args.config, require_api_key_values=True)
        asyncio.run(annotate(args.input, args.output, config))


if __name__ == "__main__":
    main()
