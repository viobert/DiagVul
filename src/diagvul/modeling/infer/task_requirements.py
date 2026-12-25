from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Mapping

from diagvul.modeling.infer.strategy_ids import (
    SCORE_AUTHORITATIVE_SINGLE_TOKEN_LOGPROB_STRATEGY_ID,
    SINGLE_TOKEN_LOGPROB_STRATEGY_ID,
    STRUCTURED_VULNERABILITY_MULTI_JSON_GENERATION_STRATEGY_ID,
    STRUCTURED_VULNERABILITY_SINGLE_JSON_GENERATION_STRATEGY_ID,
    TERMINAL_BRANCH_CLASS_MASS_STRATEGY_ID,
)


BINARY_TASK_SCHEMA_VERSION = "diagvul.binary-task.v1"
STRUCTURED_VULNERABILITY_TASK_SCHEMA_VERSION = (
    "diagvul.structured-vulnerability-task.v1"
)
INFERENCE_RECIPE_SCHEMA_V1 = "diagvul.inference-recipe.v1"
INFERENCE_RECIPE_SCHEMA_V2 = "diagvul.inference-recipe.v2"

GENERATION_FIELDS: Final = (
    "n",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "max_tokens",
    "min_tokens",
    "logprobs",
    "top_logprobs",
    "structured_choice",
)


def _frozen_generation(
    *,
    max_tokens: int,
    min_tokens: int,
    logprobs: bool,
    top_logprobs: int,
    structured_choice: bool,
) -> Mapping[str, Any]:
    return MappingProxyType(
        {
            "n": 1,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "repetition_penalty": 1.0,
            "max_tokens": max_tokens,
            "min_tokens": min_tokens,
            "logprobs": logprobs,
            "top_logprobs": top_logprobs,
            "structured_choice": structured_choice,
        }
    )


@dataclass(frozen=True, slots=True)
class GenerationRequirements:
    task_values: Mapping[str, Any]
    runtime_overridable: bool
    runtime_requires_logprobs: bool
    runtime_requires_structured_choice: bool
    runtime_min_top_logprobs: int

    def validate_task(self, generation: Mapping[str, Any], schema_version: str) -> None:
        drifted = {
            field: {"actual": generation[field], "required": required}
            for field, required in self.task_values.items()
            if generation[field] != required
        }
        if drifted:
            raise ValueError(f"{schema_version} generation protocol drift: {drifted}")

    def validate_runtime(
        self,
        generation: Mapping[str, Any],
        task_generation: Mapping[str, Any],
    ) -> None:
        if not self.runtime_overridable:
            if dict(generation) != dict(task_generation):
                raise ValueError(
                    "selected task requires generation to equal its task contract"
                )
            return
        if generation["n"] != 1:
            raise ValueError("runtime-overridable generation requires n=1")
        if self.runtime_requires_logprobs and not generation["logprobs"]:
            raise ValueError("probability scoring requires generation.logprobs=true")
        if (
            self.runtime_requires_structured_choice
            and not generation["structured_choice"]
        ):
            raise ValueError(
                "probability scoring requires generation.structured_choice=true"
            )
        if generation["top_logprobs"] < self.runtime_min_top_logprobs:
            raise ValueError(
                "generation.top_logprobs must be >= "
                f"{self.runtime_min_top_logprobs} for the selected task"
            )


@dataclass(frozen=True, slots=True)
class RunPurposeRule:
    cohort_name: str
    result_root: str
    artifact_mode: str
    clean_source_required: bool


@dataclass(frozen=True, slots=True)
class RunPurposePolicy:
    required: bool
    rules: Mapping[str, RunPurposeRule]

    def validate(
        self,
        purpose: str | None,
        *,
        selection_mode: str,
        cohort_name: str | None,
        result_root: str,
        source_dirty: bool | None,
    ) -> RunPurposeRule | None:
        if purpose is None:
            if self.required:
                raise ValueError("selected task requires an explicit run purpose")
            return None
        if not isinstance(purpose, str) or not purpose:
            raise TypeError("run purpose must be a non-empty string")
        try:
            rule = self.rules[purpose]
        except KeyError as exc:
            raise ValueError(
                f"run purpose must be one of {sorted(self.rules)!r} for the "
                f"selected task, actual={purpose!r}"
            ) from exc
        if selection_mode != "cohort" or cohort_name != rule.cohort_name:
            raise ValueError(
                f"run purpose {purpose!r} requires cohort "
                f"{rule.cohort_name!r}"
            )
        if result_root != rule.result_root:
            raise ValueError(
                f"run purpose {purpose!r} requires artifacts.result_root="
                f"{rule.result_root!r}"
            )
        if source_dirty is None:
            raise ValueError("run purpose requires source provenance")
        if type(source_dirty) is not bool:
            raise TypeError("source provenance dirty state must be a boolean")
        if rule.clean_source_required and source_dirty:
            raise ValueError("formal inference requires a clean Git source tree")
        return rule


_NO_RUN_PURPOSE = RunPurposePolicy(
    required=False,
    rules=MappingProxyType({}),
)
_STRUCTURED_RUN_PURPOSE = RunPurposePolicy(
    required=True,
    rules=MappingProxyType(
        {
            "formal": RunPurposeRule(
                cohort_name="main",
                result_root="res/infer",
                artifact_mode="formal_inference",
                clean_source_required=True,
            ),
            "smoke": RunPurposeRule(
                cohort_name="smoke8",
                result_root="tmp/infer/smoke",
                artifact_mode="smoke_inference",
                clean_source_required=False,
            ),
        }
    ),
)


@dataclass(frozen=True, slots=True)
class TaskRequirements:
    schema_version: str
    generation_by_strategy: Mapping[str, GenerationRequirements]
    recipe_schemas: frozenset[str]
    main_prompt_transform: str
    thinking_by_strategy: Mapping[str, str]
    required_serving: Mapping[str, Any]
    required_dataset: Mapping[str, Any]
    selection_modes: frozenset[str]
    mode_by_strategy: Mapping[str, str]
    run_purpose_policy: RunPurposePolicy

    @property
    def strategy_ids(self) -> frozenset[str]:
        return frozenset(self.generation_by_strategy)

    def generation_for(self, strategy_id: str) -> GenerationRequirements:
        try:
            return self.generation_by_strategy[strategy_id]
        except KeyError as exc:
            raise ValueError(
                f"strategy_id must be one of {sorted(self.strategy_ids)!r}"
            ) from exc

    def thinking_mode_for(self, strategy_id: str) -> str:
        self.generation_for(strategy_id)
        return self.thinking_by_strategy[strategy_id]

    def validate_selection_mode(self, mode: str) -> None:
        if mode in self.selection_modes:
            return
        if len(self.selection_modes) == 1:
            required = next(iter(self.selection_modes))
            raise ValueError(
                f"{self.schema_version} requires selection.mode={required!r}"
            )
        raise ValueError(
            f"{self.schema_version} requires selection.mode in "
            f"{sorted(self.selection_modes)!r}"
        )

    def validate_serving(self, serving: Mapping[str, Any]) -> None:
        drifted = {
            field: {"actual": serving.get(field), "required": required}
            for field, required in self.required_serving.items()
            if serving.get(field) != required
        }
        if drifted:
            raise ValueError(
                f"{self.schema_version} serving protocol drift: {drifted}"
            )

    def validate_dataset(self, dataset: Mapping[str, Any]) -> None:
        drifted = {
            field: {"actual": dataset.get(field), "required": required}
            for field, required in self.required_dataset.items()
            if dataset.get(field) != required
        }
        if drifted:
            raise ValueError(
                f"{self.schema_version} dataset contract drift: {drifted}"
            )


_BINARY_SINGLE_GENERATION = GenerationRequirements(
    task_values=_frozen_generation(
        max_tokens=1,
        min_tokens=1,
        logprobs=True,
        top_logprobs=2,
        structured_choice=True,
    ),
    runtime_overridable=False,
    runtime_requires_logprobs=True,
    runtime_requires_structured_choice=True,
    runtime_min_top_logprobs=2,
)
_BINARY_TERMINAL_GENERATION = GenerationRequirements(
    task_values=_frozen_generation(
        max_tokens=16,
        min_tokens=1,
        logprobs=True,
        top_logprobs=2,
        structured_choice=True,
    ),
    runtime_overridable=True,
    runtime_requires_logprobs=True,
    runtime_requires_structured_choice=True,
    runtime_min_top_logprobs=2,
)
_STRUCTURED_GENERATION = GenerationRequirements(
    task_values=_frozen_generation(
        max_tokens=2048,
        min_tokens=0,
        logprobs=False,
        top_logprobs=0,
        structured_choice=False,
    ),
    runtime_overridable=False,
    runtime_requires_logprobs=False,
    runtime_requires_structured_choice=False,
    runtime_min_top_logprobs=0,
)

_COMMON_SERVING = {
    "prefix_caching": False,
    "mamba_cache_mode": "none",
    "generation_config": "vllm",
    "language_model_only": True,
}

_TASK_REQUIREMENTS: Final = MappingProxyType(
    {
        BINARY_TASK_SCHEMA_VERSION: TaskRequirements(
            schema_version=BINARY_TASK_SCHEMA_VERSION,
            generation_by_strategy=MappingProxyType(
                {
                    SINGLE_TOKEN_LOGPROB_STRATEGY_ID: _BINARY_SINGLE_GENERATION,
                    SCORE_AUTHORITATIVE_SINGLE_TOKEN_LOGPROB_STRATEGY_ID: (
                        _BINARY_SINGLE_GENERATION
                    ),
                    TERMINAL_BRANCH_CLASS_MASS_STRATEGY_ID: (
                        _BINARY_TERMINAL_GENERATION
                    ),
                }
            ),
            recipe_schemas=frozenset({INFERENCE_RECIPE_SCHEMA_V1}),
            main_prompt_transform="raw",
            thinking_by_strategy=MappingProxyType(
                {
                    SINGLE_TOKEN_LOGPROB_STRATEGY_ID: "forbidden",
                    SCORE_AUTHORITATIVE_SINGLE_TOKEN_LOGPROB_STRATEGY_ID: (
                        "forbidden"
                    ),
                    TERMINAL_BRANCH_CLASS_MASS_STRATEGY_ID: "optional",
                }
            ),
            required_serving=MappingProxyType(
                {**_COMMON_SERVING, "logprobs_mode": "raw_logprobs"}
            ),
            required_dataset=MappingProxyType(
                {
                    "split": "test",
                }
            ),
            selection_modes=frozenset(
                {"all", "range", "stratified_binary", "explicit_indices"}
            ),
            mode_by_strategy=MappingProxyType({}),
            run_purpose_policy=_NO_RUN_PURPOSE,
        ),
        STRUCTURED_VULNERABILITY_TASK_SCHEMA_VERSION: TaskRequirements(
            schema_version=STRUCTURED_VULNERABILITY_TASK_SCHEMA_VERSION,
            generation_by_strategy=MappingProxyType(
                {
                    STRUCTURED_VULNERABILITY_SINGLE_JSON_GENERATION_STRATEGY_ID: (
                        _STRUCTURED_GENERATION
                    ),
                    STRUCTURED_VULNERABILITY_MULTI_JSON_GENERATION_STRATEGY_ID: (
                        _STRUCTURED_GENERATION
                    ),
                }
            ),
            recipe_schemas=frozenset({INFERENCE_RECIPE_SCHEMA_V2}),
            main_prompt_transform="line_numbered_unpadded",
            thinking_by_strategy=MappingProxyType(
                {
                    STRUCTURED_VULNERABILITY_SINGLE_JSON_GENERATION_STRATEGY_ID: (
                        "forbidden"
                    ),
                    STRUCTURED_VULNERABILITY_MULTI_JSON_GENERATION_STRATEGY_ID: (
                        "forbidden"
                    ),
                }
            ),
            required_serving=MappingProxyType(_COMMON_SERVING),
            required_dataset=MappingProxyType(
                {
                    "split": "test",
                }
            ),
            selection_modes=frozenset({"cohort"}),
            mode_by_strategy=MappingProxyType(
                {
                    STRUCTURED_VULNERABILITY_SINGLE_JSON_GENERATION_STRATEGY_ID: (
                        "single"
                    ),
                    STRUCTURED_VULNERABILITY_MULTI_JSON_GENERATION_STRATEGY_ID: (
                        "multi"
                    ),
                }
            ),
            run_purpose_policy=_STRUCTURED_RUN_PURPOSE,
        ),
    }
)


def task_requirements(schema_version: str) -> TaskRequirements:
    if not isinstance(schema_version, str):
        raise TypeError("schema_version must be a string")
    try:
        return _TASK_REQUIREMENTS[schema_version]
    except KeyError as exc:
        raise ValueError(
            "unsupported task schema: expected one of="
            f"{sorted(_TASK_REQUIREMENTS)!r}, actual={schema_version!r}"
        ) from exc


def supported_task_schemas() -> frozenset[str]:
    return frozenset(_TASK_REQUIREMENTS)


__all__ = [
    "BINARY_TASK_SCHEMA_VERSION",
    "GENERATION_FIELDS",
    "INFERENCE_RECIPE_SCHEMA_V1",
    "INFERENCE_RECIPE_SCHEMA_V2",
    "STRUCTURED_VULNERABILITY_TASK_SCHEMA_VERSION",
    "GenerationRequirements",
    "RunPurposePolicy",
    "RunPurposeRule",
    "TaskRequirements",
    "supported_task_schemas",
    "task_requirements",
]
