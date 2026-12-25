from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

from diagvul.modeling.infer.protocols import (
    JSONObject,
    JSONValue,
    OutputProtocol,
    PredictionValidationError,
    ProtocolCapabilities,
    ServerRequirements,
    StrategyOutcome,
)
from diagvul.modeling.infer.strategy_ids import (
    SCORE_AUTHORITATIVE_SINGLE_TOKEN_LOGPROB_STRATEGY_ID,
    SINGLE_TOKEN_LOGPROB_STRATEGY_ID,
    TERMINAL_BRANCH_CLASS_MASS_STRATEGY_ID,
)

from .base import (
    ChatPreparationContext,
    InfrastructureResponseError,
    PreparedStrategy,
    RequestPlan,
    ScoringStrategy,
    StrategyConfigurationError,
    StrategyRequest,
    StrategyResponse,
    StrategyResult,
    _copy_json_object,
    correlate_responses,
)


SINGLE_TOKEN_CHOICE_PROTOCOL_ID = "diagvul.binary_single_token_choice.v1"
OUTPUT_LABEL_CHOICE_PROTOCOL_ID = "diagvul.binary_output_label_choice.v1"
TERMINAL_BRANCH_CLASS_MASS_SCORING = "terminal_branch_class_mass_raw_logprob"
CLASS_MASS_LOGSUMEXP_TOLERANCE = 1e-5
MAXIMUM_TOKENIZATION_PATHS_PER_CLASS = 4096

PROBABILITY_CAPABILITIES = ProtocolCapabilities(
    hard_classification=True,
    probability_scoring=True,
    localization=False,
)
SINGLE_TOKEN_SERVER_REQUIREMENTS = ServerRequirements(
    structured_output_kind="none",
    structured_outputs_backend=None,
    requires_logprobs=True,
    requires_return_token_ids=True,
    requires_tokenizer_eos_identity=False,
)
CLASS_MASS_SERVER_REQUIREMENTS = ServerRequirements(
    structured_output_kind="choice",
    structured_outputs_backend="xgrammar",
    requires_logprobs=True,
    requires_return_token_ids=True,
    requires_tokenizer_eos_identity=True,
)
TERMINAL_CLASS_MASS_SERVER_REQUIREMENTS = ServerRequirements(
    structured_output_kind="choice",
    structured_outputs_backend="xgrammar",
    requires_logprobs=True,
    requires_return_token_ids=True,
    requires_tokenizer_eos_identity=True,
    reasoning_mode="optional",
    structured_outputs_enable_in_reasoning=False,
)


def _stable_sigmoid(value: float) -> float:
    if value >= 0.0:
        inverse = math.exp(-value)
        return 1.0 / (1.0 + inverse)
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def _logsumexp(values: Iterable[float]) -> float:
    materialized = tuple(values)
    if not materialized:
        raise ValueError("logsumexp requires at least one value")
    maximum = max(materialized)
    if not math.isfinite(maximum):
        raise ValueError("logsumexp values must be finite")
    return maximum + math.log(sum(math.exp(value - maximum) for value in materialized))


def _audit_logprob_sort_key(item: JSONObject) -> tuple[str, int]:
    class_key = item.get("class")
    token_id = item.get("token_id")
    if not isinstance(class_key, str):
        raise RuntimeError("internal audit logprob is missing its class")
    if isinstance(token_id, bool) or not isinstance(token_id, int):
        raise RuntimeError("internal audit logprob is missing its token ID")
    return class_key, token_id


def _attribute(parent: Any, name: str, location: str) -> Any:
    try:
        return getattr(parent, name)
    except AttributeError as exc:
        raise StrategyConfigurationError(f"{location} is missing {name!r}") from exc


@dataclass(frozen=True, slots=True)
class BinaryClassSpec:
    positive_class: str
    negative_class: str
    threshold: float

    def __post_init__(self) -> None:
        string_values = {
            "positive_class": self.positive_class,
            "negative_class": self.negative_class,
        }
        for name, value in string_values.items():
            if not isinstance(value, str) or not value or value != value.strip():
                raise StrategyConfigurationError(
                    f"classes.{name} must be a non-empty stripped string"
                )
        if self.positive_class == self.negative_class:
            raise StrategyConfigurationError("binary class keys must be distinct")
        if isinstance(self.threshold, bool) or not isinstance(
            self.threshold, (int, float)
        ):
            raise StrategyConfigurationError("classes.threshold must be numeric")
        if (
            not math.isfinite(float(self.threshold))
            or not 0.0 <= float(self.threshold) <= 1.0
        ):
            raise StrategyConfigurationError("classes.threshold must be in [0, 1]")

    @property
    def classes(self) -> tuple[str, str]:
        return self.positive_class, self.negative_class


@dataclass(frozen=True, slots=True)
class GenerationSettings:
    n: int
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    frequency_penalty: float
    repetition_penalty: float
    max_tokens: int
    min_tokens: int
    logprobs: bool
    top_logprobs: int
    structured_choice: bool

    def request_fields(self) -> JSONObject:
        return {
            "n": self.n,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "repetition_penalty": self.repetition_penalty,
            "max_tokens": self.max_tokens,
            "min_tokens": self.min_tokens,
            "logprobs": self.logprobs,
            "top_logprobs": self.top_logprobs,
        }


@dataclass(frozen=True, slots=True)
class TokenizationBinding:
    canonical_token_ids: Mapping[str, tuple[int, ...]]
    valid_tokenizations: Mapping[str, tuple[tuple[int, ...], ...]]
    first_token_ids: Mapping[str, tuple[int, ...]]
    first_token_text_by_id: Mapping[int, str]
    candidate_text_by_class: Mapping[str, str]
    terminal_token_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        mapping_fields = (
            "canonical_token_ids",
            "valid_tokenizations",
            "first_token_ids",
            "first_token_text_by_id",
            "candidate_text_by_class",
        )
        if any(
            not isinstance(getattr(self, field), Mapping) for field in mapping_fields
        ):
            raise StrategyConfigurationError(
                "tokenization binding collections must be mappings"
            )
        # Detach every nested collection from preparation-local dictionaries.
        # The dataclass is frozen, and these copies prevent retained input aliases
        # from changing the scoring protocol after it has been prepared.
        object.__setattr__(
            self,
            "canonical_token_ids",
            {
                class_key: tuple(token_ids)
                for class_key, token_ids in self.canonical_token_ids.items()
            },
        )
        object.__setattr__(
            self,
            "valid_tokenizations",
            {
                class_key: tuple(tuple(path) for path in paths)
                for class_key, paths in self.valid_tokenizations.items()
            },
        )
        object.__setattr__(
            self,
            "first_token_ids",
            {
                class_key: tuple(token_ids)
                for class_key, token_ids in self.first_token_ids.items()
            },
        )
        object.__setattr__(
            self,
            "first_token_text_by_id",
            dict(self.first_token_text_by_id),
        )
        object.__setattr__(
            self,
            "candidate_text_by_class",
            dict(self.candidate_text_by_class),
        )
        object.__setattr__(self, "terminal_token_ids", tuple(self.terminal_token_ids))
        key_sets = (
            set(self.canonical_token_ids),
            set(self.valid_tokenizations),
            set(self.first_token_ids),
            set(self.candidate_text_by_class),
        )
        if not key_sets[0] or any(keys != key_sets[0] for keys in key_sets[1:]):
            raise StrategyConfigurationError(
                "tokenization binding maps must contain the same classes"
            )
        if len(key_sets[0]) != 2:
            raise StrategyConfigurationError(
                "tokenization binding must describe exactly two classes"
            )
        for class_key in key_sets[0]:
            canonical = tuple(self.canonical_token_ids[class_key])
            paths = tuple(tuple(path) for path in self.valid_tokenizations[class_key])
            first_ids = tuple(self.first_token_ids[class_key])
            if not canonical or not paths or canonical not in paths:
                raise StrategyConfigurationError(
                    f"class {class_key!r} has an invalid canonical tokenization"
                )
            if any(
                not path
                or any(
                    isinstance(token_id, bool) or not isinstance(token_id, int)
                    for token_id in path
                )
                for path in paths
            ):
                raise StrategyConfigurationError(
                    "tokenization paths must be integer sequences"
                )
            expected_first = tuple(sorted({path[0] for path in paths}))
            if tuple(sorted(first_ids)) != expected_first:
                raise StrategyConfigurationError(
                    f"class {class_key!r} first-token set does not match its paths"
                )
            candidate_text = self.candidate_text_by_class[class_key]
            if not isinstance(candidate_text, str) or not candidate_text:
                raise StrategyConfigurationError(
                    "candidate texts must be non-empty strings"
                )
        all_first_ids = {
            class_key: set(ids) for class_key, ids in self.first_token_ids.items()
        }
        first, second = tuple(all_first_ids)
        if all_first_ids[first] & all_first_ids[second]:
            raise StrategyConfigurationError("binary classes share a first token ID")
        union = set().union(*all_first_ids.values())
        if set(self.first_token_text_by_id) != union:
            raise StrategyConfigurationError(
                "first-token decoded text map must bind every and only candidate ID"
            )
        texts = tuple(self.first_token_text_by_id[token_id] for token_id in union)
        if any(not isinstance(text, str) or not text for text in texts) or len(
            set(texts)
        ) != len(texts):
            raise StrategyConfigurationError(
                "first-token decoded texts must be non-empty and distinct"
            )
        if any(
            isinstance(token_id, bool) or not isinstance(token_id, int)
            for token_id in self.terminal_token_ids
        ):
            raise StrategyConfigurationError("terminal token IDs must be integers")


class BinaryChoiceProtocol(OutputProtocol):
    """Exact textual choice syntax; probability scoring remains strategy-owned."""

    capabilities = PROBABILITY_CAPABILITIES

    def __init__(
        self,
        *,
        protocol_id: str,
        candidates: Mapping[str, str],
        server_requirements: ServerRequirements,
        use_structured_choice: bool,
    ) -> None:
        if len(candidates) != 2 or any(
            not isinstance(key, str)
            or not key
            or not isinstance(value, str)
            or not value
            for key, value in candidates.items()
        ):
            raise StrategyConfigurationError(
                "binary protocol candidates must be two non-empty string pairs"
            )
        if len(set(candidates.values())) != 2:
            raise StrategyConfigurationError(
                "binary protocol candidate texts must differ"
            )
        self.protocol_id = protocol_id
        self._candidates = dict(candidates)
        self.server_requirements = server_requirements
        self._use_structured_choice = use_structured_choice

    def request_fields(self) -> JSONObject:
        if not self._use_structured_choice:
            return {}
        return {"structured_outputs": {"choice": list(self._candidates.values())}}

    def parse(self, raw_text: str, *, line_count: int) -> StrategyOutcome:
        del line_count
        if not isinstance(raw_text, str):
            raise TypeError("raw_text must be a string")
        matching = [
            class_key
            for class_key, candidate in self._candidates.items()
            if raw_text == candidate
        ]
        if len(matching) != 1:
            return StrategyOutcome(
                protocol_id=self.protocol_id,
                status="invalid_prediction",
                raw_text=raw_text,
                parsed_output={"text": raw_text},
                canonical_output=None,
                validation_errors=(
                    PredictionValidationError(
                        code="unrecognized_choice",
                        path=(),
                        message="model output does not exactly match one configured choice",
                    ),
                ),
            )
        return StrategyOutcome(
            protocol_id=self.protocol_id,
            status="valid",
            raw_text=raw_text,
            parsed_output={"text": raw_text},
            canonical_output={"generated_class": matching[0]},
            validation_errors=(),
        )


def _read_class_spec(task: Any) -> BinaryClassSpec:
    classes = _attribute(task, "classes", "task")
    positive = _attribute(classes, "positive", "task.classes")
    negative = _attribute(classes, "negative", "task.classes")
    return BinaryClassSpec(
        positive_class=positive,
        negative_class=negative,
        threshold=float(_attribute(classes, "threshold", "task.classes")),
    )


def _read_output_labels(task: Any, class_spec: BinaryClassSpec) -> dict[str, str]:
    output_labels = _attribute(task, "output_labels", "task")
    mapping = {
        class_spec.positive_class: _attribute(
            output_labels, "positive", "task.output_labels"
        ),
        class_spec.negative_class: _attribute(
            output_labels, "negative", "task.output_labels"
        ),
    }
    if any(
        not isinstance(label, str) or not label or label != label.strip()
        for label in mapping.values()
    ):
        raise StrategyConfigurationError(
            "task.output_labels must contain non-empty stripped strings"
        )
    if len(set(mapping.values())) != 2:
        raise StrategyConfigurationError("task.output_labels must be distinct")
    return mapping


def _read_generation(
    task: Any, *, allow_sampling: bool = False
) -> GenerationSettings:
    source = _attribute(task, "generation", "task")
    settings = GenerationSettings(
        n=_attribute(source, "n", "task.generation"),
        temperature=float(_attribute(source, "temperature", "task.generation")),
        top_p=float(_attribute(source, "top_p", "task.generation")),
        top_k=_attribute(source, "top_k", "task.generation"),
        min_p=float(_attribute(source, "min_p", "task.generation")),
        presence_penalty=float(
            _attribute(source, "presence_penalty", "task.generation")
        ),
        frequency_penalty=float(
            _attribute(source, "frequency_penalty", "task.generation")
        ),
        repetition_penalty=float(
            _attribute(source, "repetition_penalty", "task.generation")
        ),
        max_tokens=_attribute(source, "max_tokens", "task.generation"),
        min_tokens=_attribute(source, "min_tokens", "task.generation"),
        logprobs=_attribute(source, "logprobs", "task.generation"),
        top_logprobs=_attribute(source, "top_logprobs", "task.generation"),
        structured_choice=_attribute(source, "structured_choice", "task.generation"),
    )
    integer_fields = {
        "n": settings.n,
        "top_k": settings.top_k,
        "max_tokens": settings.max_tokens,
        "min_tokens": settings.min_tokens,
        "top_logprobs": settings.top_logprobs,
    }
    for name, value in integer_fields.items():
        minimum = 0 if name in {"top_k", "min_tokens"} else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise StrategyConfigurationError(
                f"task.generation.{name} must be an integer >= {minimum}"
            )
    numeric_values = (
        settings.temperature,
        settings.top_p,
        settings.min_p,
        settings.presence_penalty,
        settings.frequency_penalty,
        settings.repetition_penalty,
    )
    if any(not math.isfinite(value) for value in numeric_values):
        raise StrategyConfigurationError("generation numeric values must be finite")
    if (
        type(settings.logprobs) is not bool
        or type(settings.structured_choice) is not bool
    ):
        raise StrategyConfigurationError(
            "generation logprobs/structured_choice must be booleans"
        )
    if settings.n != 1:
        raise StrategyConfigurationError(
            "binary probability strategies require n=1"
        )
    if settings.temperature < 0.0:
        raise StrategyConfigurationError(
            "binary probability strategy temperature must be non-negative"
        )
    if not allow_sampling and settings.temperature != 0.0:
        raise StrategyConfigurationError(
            "deterministic binary probability strategies require temperature=0"
        )
    if not settings.logprobs or not settings.structured_choice:
        raise StrategyConfigurationError(
            "binary probability strategies require logprobs and constrained choices"
        )
    return settings


def _template_token_ids(value: Any) -> tuple[int, ...]:
    if isinstance(value, Mapping):
        if "input_ids" not in value:
            raise StrategyConfigurationError(
                "chat template result is missing input_ids"
            )
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list) or any(
        isinstance(item, bool) or not isinstance(item, int) for item in value
    ):
        raise StrategyConfigurationError(
            "chat template tokenization must return one flat integer list"
        )
    return tuple(value)


def _apply_chat_template_ids(
    tokenizer: Any,
    messages: Sequence[Mapping[str, JSONValue]],
    *,
    add_generation_prompt: bool,
    chat_template_kwargs: JSONObject,
    continue_final_message: bool = False,
) -> tuple[int, ...]:
    if continue_final_message and add_generation_prompt:
        raise StrategyConfigurationError(
            "continue_final_message and add_generation_prompt are mutually exclusive"
        )
    try:
        rendered = tokenizer.apply_chat_template(
            list(messages),
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=continue_final_message,
            **chat_template_kwargs,
        )
    except Exception as exc:
        raise StrategyConfigurationError(
            f"tokenizer chat-template rendering failed: {type(exc).__name__}: {exc}"
        ) from exc
    return _template_token_ids(rendered)


def _resolve_chat_continuations(
    tokenizer: Any,
    messages: Sequence[Mapping[str, JSONValue]],
    candidate_texts: Sequence[str],
    *,
    chat_template_kwargs: JSONObject,
) -> dict[str, tuple[int, ...]]:
    prompt_ids = _apply_chat_template_ids(
        tokenizer,
        messages,
        add_generation_prompt=True,
        chat_template_kwargs=chat_template_kwargs,
    )

    def closed_assistant() -> dict[str, tuple[int, ...]]:
        empty_ids = _apply_chat_template_ids(
            tokenizer,
            [*messages, {"role": "assistant", "content": ""}],
            add_generation_prompt=False,
            chat_template_kwargs=chat_template_kwargs,
        )
        if empty_ids[: len(prompt_ids)] != prompt_ids:
            raise StrategyConfigurationError(
                "chat template does not preserve the generation-prompt prefix"
            )
        suffix = empty_ids[len(prompt_ids) :]
        resolved: dict[str, tuple[int, ...]] = {}
        for candidate in candidate_texts:
            full_ids = _apply_chat_template_ids(
                tokenizer,
                [*messages, {"role": "assistant", "content": candidate}],
                add_generation_prompt=False,
                chat_template_kwargs=chat_template_kwargs,
            )
            if full_ids[: len(prompt_ids)] != prompt_ids:
                raise StrategyConfigurationError(
                    f"candidate {candidate!r} does not continue the chat prompt"
                )
            if suffix:
                if full_ids[-len(suffix) :] != suffix:
                    raise StrategyConfigurationError(
                        f"candidate {candidate!r} has an unexpected assistant suffix"
                    )
                candidate_ids = full_ids[len(prompt_ids) : -len(suffix)]
            else:
                candidate_ids = full_ids[len(prompt_ids) :]
            if not candidate_ids:
                raise StrategyConfigurationError(
                    f"candidate {candidate!r} has an empty continuation"
                )
            resolved[candidate] = candidate_ids
        return resolved

    def continued_assistant() -> dict[str, tuple[int, ...]]:
        resolved: dict[str, tuple[int, ...]] = {}
        for candidate in candidate_texts:
            full_ids = _apply_chat_template_ids(
                tokenizer,
                [*messages, {"role": "assistant", "content": candidate}],
                add_generation_prompt=False,
                continue_final_message=True,
                chat_template_kwargs=chat_template_kwargs,
            )
            if full_ids[: len(prompt_ids)] != prompt_ids:
                raise StrategyConfigurationError(
                    f"candidate {candidate!r} does not continue the chat prompt"
                )
            candidate_ids = full_ids[len(prompt_ids) :]
            if not candidate_ids:
                raise StrategyConfigurationError(
                    f"candidate {candidate!r} has an empty continuation"
                )
            resolved[candidate] = candidate_ids
        return resolved

    try:
        result = closed_assistant()
    except StrategyConfigurationError as closed_error:
        try:
            result = continued_assistant()
        except StrategyConfigurationError as continued_error:
            raise StrategyConfigurationError(
                "chat template cannot resolve candidate continuations; "
                f"closed={closed_error}; continued={continued_error}"
            ) from continued_error
    if len(set(result.values())) != len(result):
        raise StrategyConfigurationError(
            "candidate texts resolve to the same continuation token IDs"
        )
    return result


def _decode_exact_candidate(
    tokenizer: Any,
    token_ids: tuple[int, ...],
    configured_text: str,
) -> str:
    decoded = tokenizer.decode(
        list(token_ids),
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    if not isinstance(decoded, str) or not decoded:
        raise StrategyConfigurationError("candidate continuation decodes to empty text")
    leading = decoded[: len(decoded) - len(decoded.lstrip())]
    if decoded != configured_text and not (
        leading and decoded.lstrip() == configured_text
    ):
        raise StrategyConfigurationError(
            "candidate continuation differs from configured text except for "
            f"structural leading whitespace: configured={configured_text!r}, "
            f"decoded={decoded!r}"
        )
    return decoded


def _enumerate_output_label_tokenizations(
    tokenizer: Any,
    output_labels: Mapping[str, str],
    *,
    maximum_paths_per_class: int = MAXIMUM_TOKENIZATION_PATHS_PER_CLASS,
    decode_batch_size: int = 8192,
) -> tuple[
    dict[str, tuple[int, ...]],
    dict[str, tuple[tuple[int, ...], ...]],
    dict[str, tuple[int, ...]],
    dict[int, str],
]:
    if maximum_paths_per_class < 1 or decode_batch_size < 1:
        raise StrategyConfigurationError(
            "tokenization enumeration limits must be positive"
        )
    if len(output_labels) != 2 or any(
        not isinstance(text, str) or not text for text in output_labels.values()
    ):
        raise StrategyConfigurationError(
            "output labels must contain exactly two non-empty strings"
        )
    if len(set(output_labels.values())) != 2:
        raise StrategyConfigurationError("output labels must be distinct")
    try:
        vocabulary_size = len(tokenizer)
    except Exception as exc:
        raise StrategyConfigurationError(
            "tokenizer does not expose its vocabulary size"
        ) from exc
    if (
        isinstance(vocabulary_size, bool)
        or not isinstance(vocabulary_size, int)
        or vocabulary_size < 1
    ):
        raise StrategyConfigurationError("tokenizer vocabulary size must be positive")
    special_ids = {
        token_id
        for token_id in getattr(tokenizer, "all_special_ids", ())
        if isinstance(token_id, int) and not isinstance(token_id, bool)
    }
    suffixes = {
        text[position:]
        for text in output_labels.values()
        for position in range(len(text))
    }
    token_text_by_id: dict[int, str] = {}
    saw_replacement = False
    for start in range(0, vocabulary_size, decode_batch_size):
        ids = list(range(start, min(start + decode_batch_size, vocabulary_size)))
        decoded = tokenizer.batch_decode(
            [[token_id] for token_id in ids],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if not isinstance(decoded, list) or len(decoded) != len(ids):
            raise StrategyConfigurationError(
                "tokenizer.batch_decode returned an invalid result"
            )
        for token_id, text in zip(ids, decoded, strict=True):
            saw_replacement = saw_replacement or (
                isinstance(text, str) and "\ufffd" in text
            )
            if (
                token_id not in special_ids
                and isinstance(text, str)
                and text
                and any(suffix.startswith(text) for suffix in suffixes)
            ):
                token_text_by_id[token_id] = text
    if saw_replacement and any(
        not value.isascii() for value in output_labels.values()
    ):
        raise StrategyConfigurationError(
            "exhaustive non-ASCII output-label enumeration is unsupported for "
            "tokenizers with singleton replacement characters"
        )

    canonical: dict[str, tuple[int, ...]] = {}
    paths_by_class: dict[str, tuple[tuple[int, ...], ...]] = {}
    first_by_class: dict[str, tuple[int, ...]] = {}
    for class_key, output_label in output_labels.items():
        paths_at: dict[int, list[tuple[int, ...]]] = {len(output_label): [()]}
        for position in range(len(output_label) - 1, -1, -1):
            candidate_paths: list[tuple[int, ...]] = []
            for token_id, piece in token_text_by_id.items():
                if not output_label.startswith(piece, position):
                    continue
                for tail in paths_at.get(position + len(piece), ()):
                    candidate_paths.append((token_id, *tail))
                    if len(candidate_paths) > maximum_paths_per_class:
                        raise StrategyConfigurationError(
                            "output-label tokenization path cap exceeded: "
                            f"class={class_key!r}, cap={maximum_paths_per_class}"
                        )
            if candidate_paths:
                paths_at[position] = candidate_paths
        exact_paths = tuple(sorted(set(paths_at.get(0, ()))))
        if not exact_paths:
            raise StrategyConfigurationError(
                f"output label {output_label!r} has no exact tokenization"
            )
        for path in exact_paths:
            singleton_text = "".join(token_text_by_id[token_id] for token_id in path)
            full_text = tokenizer.decode(
                list(path),
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            if singleton_text != output_label or full_text != output_label:
                raise StrategyConfigurationError(
                    "enumerated singleton tokenization disagrees with full decode: "
                    f"class={class_key!r}, token_ids={list(path)!r}"
                )
        encoded = tokenizer.encode(output_label, add_special_tokens=False)
        if not isinstance(encoded, list) or any(
            isinstance(token_id, bool) or not isinstance(token_id, int)
            for token_id in encoded
        ):
            raise StrategyConfigurationError(
                "tokenizer.encode must return an integer list"
            )
        canonical_ids = tuple(encoded)
        if canonical_ids not in exact_paths:
            raise StrategyConfigurationError(
                "canonical tokenizer encoding is absent from exact paths: "
                f"class={class_key!r}, token_ids={list(canonical_ids)!r}"
            )
        canonical[class_key] = canonical_ids
        paths_by_class[class_key] = exact_paths
        first_by_class[class_key] = tuple(sorted({path[0] for path in exact_paths}))
    first_sets = [set(value) for value in first_by_class.values()]
    overlap = first_sets[0] & first_sets[1]
    if overlap:
        raise StrategyConfigurationError(
            f"output-label classes share first token IDs: {sorted(overlap)!r}"
        )
    first_union = set().union(*first_sets)
    decoded_first = [token_text_by_id[token_id] for token_id in first_union]
    if len(set(decoded_first)) != len(decoded_first):
        raise StrategyConfigurationError(
            "output-label first-token decoded texts are ambiguous"
        )
    return (
        canonical,
        paths_by_class,
        first_by_class,
        {token_id: token_text_by_id[token_id] for token_id in sorted(first_union)},
    )


def _structural_terminal_ids(tokenizer: Any) -> tuple[int, ...]:
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        return ()
    if isinstance(eos_id, bool) or not isinstance(eos_id, int):
        raise StrategyConfigurationError(
            "tokenizer.eos_token_id must be integer or None"
        )
    return (eos_id,)


def _validate_messages(
    messages: Sequence[Mapping[str, JSONValue]],
) -> list[JSONObject]:
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        raise StrategyConfigurationError("messages must be a sequence")
    normalized: list[JSONObject] = []
    for index, message in enumerate(messages):
        copied = _copy_json_object(message, f"messages[{index}]")
        if set(copied) != {"role", "content"} or any(
            not isinstance(copied[field], str) or not copied[field]
            for field in ("role", "content")
        ):
            raise StrategyConfigurationError(
                f"messages[{index}] must contain non-empty role and content strings"
            )
        normalized.append(copied)
    if not normalized:
        raise StrategyConfigurationError("messages must not be empty")
    return normalized


def _build_binary_request(
    *,
    base_request: Mapping[str, JSONValue],
    messages: Sequence[Mapping[str, JSONValue]],
    generation: GenerationSettings,
    binding: TokenizationBinding,
    class_spec: BinaryClassSpec,
    protocol: BinaryChoiceProtocol,
    chat_context: ChatPreparationContext,
    verbalized: bool,
) -> JSONObject:
    body = _copy_json_object(base_request, "base_request")
    owned = {
        "messages",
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
        "logprob_token_ids",
        "return_token_ids",
        "include_reasoning",
        "allowed_token_ids",
        "structured_outputs",
        "chat_template_kwargs",
    }
    collisions = sorted(owned & set(body))
    if collisions:
        raise StrategyConfigurationError(
            f"base_request contains strategy-owned fields: {collisions!r}"
        )
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise StrategyConfigurationError(
            "base_request.model must be a non-empty string"
        )
    normalized_messages: list[JSONValue] = [
        message for message in _validate_messages(messages)
    ]
    body["messages"] = normalized_messages
    body.update(generation.request_fields())
    requirements = protocol.server_requirements
    if not requirements.requires_logprobs:
        raise StrategyConfigurationError(
            "binary probability protocol must require server logprobs"
        )
    if not requirements.requires_return_token_ids:
        raise StrategyConfigurationError(
            "binary probability protocol must require returned token IDs"
        )
    first_ids = binding.first_token_ids
    positive_ids = first_ids[class_spec.positive_class]
    negative_ids = first_ids[class_spec.negative_class]
    body["logprob_token_ids"] = list(positive_ids + negative_ids)
    body["return_token_ids"] = requirements.requires_return_token_ids
    if requirements.reasoning_mode == "optional":
        body["include_reasoning"] = True
    if verbalized:
        body.update(protocol.request_fields())
    else:
        if len(positive_ids) != 1 or len(negative_ids) != 1:
            raise StrategyConfigurationError(
                "single-token scoring requires one first token per class"
            )
        body["allowed_token_ids"] = [positive_ids[0], negative_ids[0]]
    if chat_context.effective_protocol_kind == "official_chat_template":
        # Official-template transport includes this field even when empty so
        # request identity is explicit and auditable.
        body["chat_template_kwargs"] = deepcopy(chat_context.chat_template_kwargs)
    elif chat_context.effective_protocol_kind != "backend_native_chat_protocol":
        raise StrategyConfigurationError(
            "unsupported effective chat protocol kind: "
            f"{chat_context.effective_protocol_kind!r}"
        )
    return body


def _response_choice_object(payload: JSONObject) -> dict[str, Any]:
    choices = payload.get("choices")
    if (
        not isinstance(choices, list)
        or len(choices) != 1
        or not isinstance(choices[0], dict)
    ):
        raise InfrastructureResponseError(
            "response.choices must contain exactly one object"
        )
    return choices[0]


def _response_choice(payload: JSONObject) -> tuple[dict[str, Any], str]:
    choice = _response_choice_object(payload)
    message = choice.get("message")
    raw_text = message.get("content") if isinstance(message, dict) else None
    if not isinstance(raw_text, str):
        raise InfrastructureResponseError(
            "response choice message.content must be a string"
        )
    return choice, raw_text


def _parse_usage(
    payload: JSONObject,
    *,
    completion_tokens: int,
    expected_prompt_tokens: int | None,
) -> dict[str, int]:
    raw = payload.get("usage")
    if not isinstance(raw, dict):
        raise InfrastructureResponseError("response.usage must be an object")
    usage: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = raw.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise InfrastructureResponseError(
                f"response.usage.{key} must be a non-negative integer"
            )
        usage[key] = value
    if usage["completion_tokens"] != completion_tokens:
        raise InfrastructureResponseError(
            "response completion-token count differs from returned token IDs"
        )
    if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
        raise InfrastructureResponseError(
            "response token usage totals are inconsistent"
        )
    if (
        expected_prompt_tokens is not None
        and usage["prompt_tokens"] != expected_prompt_tokens
    ):
        raise InfrastructureResponseError(
            "local/server prompt token count mismatch: "
            f"local={expected_prompt_tokens}, server={usage['prompt_tokens']}"
        )
    return usage


def _parse_binary_payload(
    *,
    strategy_id: str,
    payload: JSONObject,
    binding: TokenizationBinding,
    class_spec: BinaryClassSpec,
    protocol: BinaryChoiceProtocol,
    normalized_class_mass: bool,
    require_generated_scored_agreement: bool,
    expected_prompt_tokens: int | None,
) -> StrategyResult:
    choice, raw_text = _response_choice(payload)
    syntactic = protocol.parse(raw_text, line_count=1)
    if not syntactic.valid:
        # Both current strategies require server-side constrained decoding.  A
        # value outside that constraint means the serving contract was not
        # honored; it is not silently counted as a model mistake.
        raise InfrastructureResponseError(
            "constrained server returned text outside the configured choices"
        )
    finish_reason = choice.get("finish_reason")
    if normalized_class_mass and finish_reason != "stop":
        raise InfrastructureResponseError(
            "class-mass completion must finish with reason 'stop'"
        )
    raw_token_ids = choice.get("token_ids")
    if (
        not isinstance(raw_token_ids, list)
        or not raw_token_ids
        or any(
            isinstance(token_id, bool) or not isinstance(token_id, int)
            for token_id in raw_token_ids
        )
    ):
        raise InfrastructureResponseError(
            "response choice.token_ids must be a non-empty integer list"
        )
    generated_sequence = tuple(raw_token_ids)
    matching_classes = [
        class_key
        for class_key, paths in binding.valid_tokenizations.items()
        if any(
            generated_sequence == path
            or (
                binding.terminal_token_ids
                and generated_sequence == path + binding.terminal_token_ids
            )
            for path in paths
        )
    ]
    if len(matching_classes) != 1:
        raise InfrastructureResponseError(
            "generated token IDs do not match exactly one constrained class"
        )
    generated_class = matching_classes[0]
    generated_label_ids = next(
        path
        for path in binding.valid_tokenizations[generated_class]
        if generated_sequence == path
        or (
            binding.terminal_token_ids
            and generated_sequence == path + binding.terminal_token_ids
        )
    )
    terminal_ids = generated_sequence[len(generated_label_ids) :]
    if raw_text != binding.candidate_text_by_class[generated_class]:
        raise InfrastructureResponseError(
            "response content and generated token IDs identify different choices"
        )
    logprobs = choice.get("logprobs")
    content_logprobs = logprobs.get("content") if isinstance(logprobs, dict) else None
    if (
        not isinstance(content_logprobs, list)
        or len(content_logprobs) != len(generated_sequence)
        or any(not isinstance(item, dict) for item in content_logprobs)
    ):
        raise InfrastructureResponseError(
            "response must contain one logprob record per generated token"
        )
    generated_token_texts = tuple(item.get("token") for item in content_logprobs)
    if any(not isinstance(token, str) or not token for token in generated_token_texts):
        raise InfrastructureResponseError(
            "generated-token logprob records must contain non-empty token text"
        )
    if (
        normalized_class_mass
        and "".join(generated_token_texts[: len(generated_label_ids)]) != raw_text
    ):
        raise InfrastructureResponseError(
            "generated semantic token texts do not reconstruct response content"
        )
    top_logprobs = content_logprobs[0].get("top_logprobs")
    if not isinstance(top_logprobs, list):
        raise InfrastructureResponseError("response top_logprobs must be a list")
    owner_by_id = {
        token_id: class_key
        for class_key, ids in binding.first_token_ids.items()
        for token_id in ids
    }
    id_by_text = {
        decoded: token_id
        for token_id, decoded in binding.first_token_text_by_id.items()
    }
    by_id: dict[int, float] = {}
    audit_logprobs: list[JSONObject] = []
    for item in top_logprobs:
        if not isinstance(item, dict):
            continue
        text = item.get("token")
        token_id = item.get("token_id")
        if token_id is not None and (
            isinstance(token_id, bool) or not isinstance(token_id, int)
        ):
            raise InfrastructureResponseError(
                "candidate logprob token_id must be integer when present"
            )
        if token_id is None:
            if not isinstance(text, str):
                continue
            token_id = id_by_text.get(text)
            if token_id is None:
                continue
        elif token_id not in owner_by_id:
            if text in id_by_text:
                raise InfrastructureResponseError(
                    "candidate logprob token ID and decoded text disagree"
                )
            continue
        if text != binding.first_token_text_by_id[token_id]:
            raise InfrastructureResponseError(
                "candidate logprob token ID and decoded text disagree"
            )
        value = item.get("logprob")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InfrastructureResponseError("candidate logprob must be numeric")
        parsed = float(value)
        if not math.isfinite(parsed):
            raise InfrastructureResponseError("candidate logprob must be finite")
        if token_id in by_id:
            raise InfrastructureResponseError(
                f"duplicate candidate logprob for token ID {token_id}"
            )
        by_id[token_id] = parsed
        audit_logprobs.append(
            {
                "class": owner_by_id[token_id],
                "token_id": token_id,
                "decoded_token": binding.first_token_text_by_id[token_id],
                "logprob": parsed,
            }
        )
    if set(by_id) != set(owner_by_id):
        raise InfrastructureResponseError(
            "response is missing configured first-token logprobs: "
            f"found={sorted(by_id)!r}, expected={sorted(owner_by_id)!r}"
        )
    positive_logp = _logsumexp(
        by_id[token_id]
        for token_id in binding.first_token_ids[class_spec.positive_class]
    )
    negative_logp = _logsumexp(
        by_id[token_id]
        for token_id in binding.first_token_ids[class_spec.negative_class]
    )
    total_mass = _logsumexp((positive_logp, negative_logp))
    if normalized_class_mass and not math.isclose(
        total_mass,
        0.0,
        rel_tol=0.0,
        abs_tol=CLASS_MASS_LOGSUMEXP_TOLERANCE,
    ):
        raise InfrastructureResponseError(
            "grammar-conditioned class logprobs do not sum to one: "
            f"logsumexp={total_mass}"
        )
    delta = positive_logp - negative_logp
    probability = math.exp(positive_logp - total_mass)
    if not math.isclose(
        probability, _stable_sigmoid(delta), rel_tol=1e-12, abs_tol=1e-15
    ):
        raise InfrastructureResponseError(
            "class-mass probability and sigmoid(delta) disagree"
        )
    scored_class = (
        class_spec.positive_class
        if positive_logp >= negative_logp
        else class_spec.negative_class
    )
    if require_generated_scored_agreement and scored_class != generated_class:
        raise InfrastructureResponseError(
            "generated single-token choice disagrees with its raw logprob scores"
        )
    usage = _parse_usage(
        payload,
        completion_tokens=len(generated_sequence),
        expected_prompt_tokens=expected_prompt_tokens,
    )
    response_fields: dict[str, str] = {}
    for field in ("id", "model", "system_fingerprint"):
        value = payload.get(field)
        if not isinstance(value, str) or not value:
            raise InfrastructureResponseError(
                f"response.{field} must be a non-empty string"
            )
        response_fields[field] = value
    outcome = StrategyOutcome(
        protocol_id=protocol.protocol_id,
        status="valid",
        raw_text=raw_text,
        parsed_output={"text": raw_text},
        canonical_output={
            "generated_class": generated_class,
            "scored_class": scored_class,
            "generated_scored_class_agreement": generated_class == scored_class,
        },
        validation_errors=(),
    )
    usage_json: JSONObject = {
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "total_tokens": usage["total_tokens"],
    }
    audit_logprobs.sort(key=_audit_logprob_sort_key)
    first_token_logprobs: list[JSONValue] = [item for item in audit_logprobs]
    return StrategyResult(
        strategy_id=strategy_id,
        outcome=outcome,
        scores={
            "logp_positive": positive_logp,
            "logp_negative": negative_logp,
            "class_mass_logsumexp": total_mass,
            "delta": delta,
            "positive_probability": probability,
        },
        audit={
            "response_id": response_fields["id"],
            "response_model": response_fields["model"],
            "system_fingerprint": response_fields["system_fingerprint"],
            "finish_reason": finish_reason,
            "usage": usage_json,
            "generated_token_ids": list(generated_sequence),
            "generated_label_token_ids": list(generated_label_ids),
            "generated_terminal_token_ids": list(terminal_ids),
            "generated_token_texts": list(generated_token_texts),
            "first_token_logprobs": first_token_logprobs,
        },
    )


def _subsequence_positions(
    sequence: tuple[int, ...], subsequence: tuple[int, ...]
) -> tuple[int, ...]:
    if not subsequence:
        return ()
    width = len(subsequence)
    return tuple(
        index
        for index in range(len(sequence) - width + 1)
        if sequence[index : index + width] == subsequence
    )


def _terminal_label_match(
    generated_sequence: tuple[int, ...],
    binding: TokenizationBinding,
) -> tuple[tuple[str, tuple[int, ...], tuple[int, ...], int], ...]:
    matches: list[tuple[str, tuple[int, ...], tuple[int, ...], int]] = []
    terminals = (
        (binding.terminal_token_ids, ()) if binding.terminal_token_ids else ((),)
    )
    for generated_class, paths in binding.valid_tokenizations.items():
        for path in paths:
            for terminal in terminals:
                suffix = path + terminal
                if len(suffix) <= len(generated_sequence) and (
                    generated_sequence[-len(suffix) :] == suffix
                ):
                    matches.append(
                        (
                            generated_class,
                            path,
                            terminal,
                            len(generated_sequence) - len(suffix),
                        )
                    )
    return tuple(matches)


def _terminal_response_evidence(
    choice: Mapping[str, Any], generated_sequence: tuple[int, ...]
) -> str:
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    return (
        f"finish_reason={choice.get('finish_reason')!r}, "
        f"message_type={type(message).__name__}, "
        f"content_type={type(content).__name__}, "
        f"generated_token_count={len(generated_sequence)}, "
        f"generated_token_tail={list(generated_sequence[-16:])!r}"
    )


def _parse_terminal_binary_payload(
    *,
    strategy_id: str,
    payload: JSONObject,
    binding: TokenizationBinding,
    class_spec: BinaryClassSpec,
    protocol: BinaryChoiceProtocol,
    expected_prompt_tokens: int | None,
    thinking_enabled: bool,
    think_end_token_ids: tuple[int, ...],
) -> StrategyResult:
    choice = _response_choice_object(payload)
    raw_token_ids = choice.get("token_ids")
    if (
        not isinstance(raw_token_ids, list)
        or not raw_token_ids
        or any(
            isinstance(token_id, bool) or not isinstance(token_id, int)
            for token_id in raw_token_ids
        )
    ):
        raise InfrastructureResponseError(
            "response choice.token_ids must be a non-empty integer list"
        )
    generated_sequence = tuple(raw_token_ids)
    evidence = _terminal_response_evidence(choice, generated_sequence)
    if choice.get("finish_reason") != "stop":
        raise InfrastructureResponseError(
            "class-mass completion must finish with reason 'stop': " + evidence
        )
    logprobs = choice.get("logprobs")
    content_logprobs = logprobs.get("content") if isinstance(logprobs, dict) else None
    if (
        not isinstance(content_logprobs, list)
        or len(content_logprobs) != len(generated_sequence)
        or any(not isinstance(item, dict) for item in content_logprobs)
    ):
        raise InfrastructureResponseError(
            "response must contain one logprob record per generated token"
        )
    generated_token_texts = tuple(item.get("token") for item in content_logprobs)
    if any(not isinstance(token, str) for token in generated_token_texts):
        raise InfrastructureResponseError(
            "generated-token logprob records must contain string token text"
        )

    message = choice.get("message")
    if not isinstance(message, dict):
        raise InfrastructureResponseError(
            "response choice.message must be an object: " + evidence
        )
    response_content = message.get("content")
    if response_content is not None and not isinstance(response_content, str):
        raise InfrastructureResponseError(
            "response choice message.content must be a string or null: " + evidence
        )
    reasoning = message.get("reasoning")
    marker_positions = _subsequence_positions(generated_sequence, think_end_token_ids)
    if thinking_enabled:
        if not isinstance(reasoning, str) or not reasoning.strip():
            raise InfrastructureResponseError(
                "thinking response message.reasoning must be non-empty"
            )
        if len(marker_positions) != 1:
            raise InfrastructureResponseError(
                "thinking response must contain exactly one </think> token boundary"
            )
        marker_start = marker_positions[0]
        marker_end = marker_start + len(think_end_token_ids)
        reasoning_sha256: str | None = hashlib.sha256(
            reasoning.encode("utf-8")
        ).hexdigest()
        reasoning_token_count = marker_start
        probability_conditioning = "P(label | prompt, sampled reasoning)"
    else:
        if reasoning not in {None, ""}:
            raise InfrastructureResponseError(
                "no-think response must not contain message.reasoning"
            )
        if marker_positions:
            raise InfrastructureResponseError(
                "no-think response unexpectedly contains a </think> boundary"
            )
        marker_start = None
        marker_end = 0
        reasoning = None
        reasoning_sha256 = None
        reasoning_token_count = 0
        probability_conditioning = "P(label | prompt)"

    boundary_matches = []
    for match in _terminal_label_match(generated_sequence, binding):
        _, _, _, candidate_start = match
        if thinking_enabled:
            if candidate_start < marker_end:
                continue
            separator_text = "".join(generated_token_texts[marker_end:candidate_start])
            if separator_text and not separator_text.isspace():
                continue
        elif candidate_start != 0:
            continue
        boundary_matches.append(match)
    if len(boundary_matches) != 1:
        raise InfrastructureResponseError(
            "generated token IDs and terminal boundary do not identify exactly "
            f"one configured final label (matches={len(boundary_matches)}): " + evidence
        )
    generated_class, label_ids, terminal_ids, label_start = boundary_matches[0]
    label_end = label_start + len(label_ids)
    raw_text = binding.candidate_text_by_class[generated_class]
    if response_content is not None and response_content != raw_text:
        raise InfrastructureResponseError(
            "response content and terminal token IDs identify different final "
            "labels: " + evidence
        )
    if "".join(generated_token_texts[label_start:label_end]) != raw_text:
        raise InfrastructureResponseError(
            "terminal label token texts do not reconstruct response content"
        )
    separator_token_ids = generated_sequence[marker_end:label_start]

    full_usage = _parse_usage(
        payload,
        completion_tokens=len(generated_sequence),
        expected_prompt_tokens=expected_prompt_tokens,
    )
    label_sequence_end = label_end + len(terminal_ids)
    trimmed_logprobs = content_logprobs[label_start:label_sequence_end]
    synthetic_payload = deepcopy(payload)
    synthetic_choice = synthetic_payload["choices"][0]
    if not isinstance(synthetic_choice, dict):
        raise InfrastructureResponseError("response choice must be an object")
    synthetic_message = synthetic_choice.get("message")
    if not isinstance(synthetic_message, dict):
        raise InfrastructureResponseError("response choice.message must be an object")
    synthetic_message["content"] = raw_text
    synthetic_choice["token_ids"] = list(label_ids + terminal_ids)
    synthetic_choice["logprobs"] = {"content": trimmed_logprobs}
    synthetic_payload["usage"] = {
        "prompt_tokens": full_usage["prompt_tokens"],
        "completion_tokens": len(label_ids) + len(terminal_ids),
        "total_tokens": full_usage["prompt_tokens"] + len(label_ids) + len(terminal_ids),
    }
    parsed = _parse_binary_payload(
        strategy_id=strategy_id,
        payload=synthetic_payload,
        binding=binding,
        class_spec=class_spec,
        protocol=protocol,
        normalized_class_mass=True,
        require_generated_scored_agreement=False,
        expected_prompt_tokens=expected_prompt_tokens,
    )
    audit = dict(parsed.audit)
    audit.update(
        {
            "usage": full_usage,
            "thinking_enabled": thinking_enabled,
            "probability_conditioning": probability_conditioning,
            "reasoning": reasoning,
            "reasoning_sha256": reasoning_sha256,
            "reasoning_token_count": reasoning_token_count,
            "think_end_token_ids": list(think_end_token_ids),
            "think_end_start": marker_start,
            "separator_token_ids": list(separator_token_ids),
            "label_token_position": label_start,
            "final_content": raw_text,
            "final_content_sha256": hashlib.sha256(
                raw_text.encode("utf-8")
            ).hexdigest(),
        }
    )
    return StrategyResult(
        strategy_id=strategy_id,
        outcome=parsed.outcome,
        scores=parsed.scores,
        audit=audit,
    )


@dataclass(frozen=True, slots=True)
class PreparedBinaryStrategy(PreparedStrategy):
    strategy_id: str
    class_spec: BinaryClassSpec
    generation: GenerationSettings
    binding: TokenizationBinding
    output_protocol: BinaryChoiceProtocol
    chat_context: ChatPreparationContext
    normalized_class_mass: bool
    require_generated_scored_agreement: bool
    terminal_branch: bool = False
    thinking_enabled: bool = False
    think_end_token_ids: tuple[int, ...] = ()

    @property
    def capabilities(self) -> ProtocolCapabilities:
        return PROBABILITY_CAPABILITIES

    @property
    def server_requirements(self) -> ServerRequirements:
        return self.output_protocol.server_requirements

    def build_request(
        self,
        base_request: Mapping[str, JSONValue],
        messages: Sequence[Mapping[str, JSONValue]],
        *,
        sample_context: Mapping[str, JSONValue],
    ) -> RequestPlan:
        context = _copy_json_object(sample_context, "sample_context")
        expected_prompt_tokens = context.get("expected_prompt_tokens")
        if expected_prompt_tokens is not None and (
            isinstance(expected_prompt_tokens, bool)
            or not isinstance(expected_prompt_tokens, int)
            or expected_prompt_tokens < 0
        ):
            raise StrategyConfigurationError(
                "sample_context.expected_prompt_tokens must be a non-negative integer"
            )
        body = _build_binary_request(
            base_request=base_request,
            messages=messages,
            generation=self.generation,
            binding=self.binding,
            class_spec=self.class_spec,
            protocol=self.output_protocol,
            chat_context=self.chat_context,
            verbalized=self.normalized_class_mass,
        )
        return RequestPlan(
            strategy_id=self.strategy_id,
            requests=(StrategyRequest(request_key="score", body=body),),
            parse_context={"expected_prompt_tokens": expected_prompt_tokens},
        )

    def parse_response(
        self,
        plan: RequestPlan,
        responses: Sequence[StrategyResponse],
    ) -> StrategyResult:
        if plan.strategy_id != self.strategy_id:
            raise StrategyConfigurationError(
                "request plan was built by a different strategy"
            )
        expected = plan.parse_context.get("expected_prompt_tokens")
        if expected is not None and (
            isinstance(expected, bool) or not isinstance(expected, int)
        ):
            raise StrategyConfigurationError(
                "request plan contains an invalid expected_prompt_tokens"
            )
        payload = correlate_responses(plan, responses)["score"]
        if self.terminal_branch:
            parsed = _parse_terminal_binary_payload(
                strategy_id=self.strategy_id,
                payload=payload,
                binding=self.binding,
                class_spec=self.class_spec,
                protocol=self.output_protocol,
                expected_prompt_tokens=expected,
                thinking_enabled=self.thinking_enabled,
                think_end_token_ids=self.think_end_token_ids,
            )
        else:
            parsed = _parse_binary_payload(
                strategy_id=self.strategy_id,
                payload=payload,
                binding=self.binding,
                class_spec=self.class_spec,
                protocol=self.output_protocol,
                normalized_class_mass=self.normalized_class_mass,
                require_generated_scored_agreement=(
                    self.require_generated_scored_agreement
                ),
                expected_prompt_tokens=expected,
            )
        return StrategyResult(
            strategy_id=self.strategy_id,
            outcome=parsed.outcome,
            scores=parsed.scores,
            audit={"request_count": len(plan.requests), **parsed.audit},
        )


class SingleTokenLogprobStrategy(ScoringStrategy):
    strategy_id = SINGLE_TOKEN_LOGPROB_STRATEGY_ID
    capabilities = PROBABILITY_CAPABILITIES
    server_requirements = SINGLE_TOKEN_SERVER_REQUIREMENTS
    require_generated_scored_agreement = True

    def prepare(
        self,
        *,
        tokenizer: Any,
        task: Any,
        chat_context: ChatPreparationContext,
    ) -> PreparedStrategy:
        if not isinstance(chat_context, ChatPreparationContext):
            raise TypeError("chat_context must be a ChatPreparationContext")
        class_spec = _read_class_spec(task)
        generation = _read_generation(task)
        candidate_by_class = _read_output_labels(task, class_spec)
        by_candidate = _resolve_chat_continuations(
            tokenizer,
            chat_context.candidate_messages,
            tuple(candidate_by_class.values()),
            chat_template_kwargs=chat_context.chat_template_kwargs,
        )
        canonical = {
            class_key: by_candidate[candidate]
            for class_key, candidate in candidate_by_class.items()
        }
        if any(len(token_ids) != 1 for token_ids in canonical.values()):
            raise StrategyConfigurationError(
                "single-token strategy requires each chat continuation to be one token"
            )
        if generation.max_tokens != 1 or generation.min_tokens not in {0, 1}:
            raise StrategyConfigurationError(
                "single-token strategy requires max_tokens=1 and min_tokens in {0, 1}"
            )
        decoded_candidates = {
            class_key: _decode_exact_candidate(
                tokenizer, canonical[class_key], candidate_by_class[class_key]
            )
            for class_key in class_spec.classes
        }
        first_text = {
            canonical[class_key][0]: decoded_candidates[class_key]
            for class_key in class_spec.classes
        }
        binding = TokenizationBinding(
            canonical_token_ids=canonical,
            valid_tokenizations={
                class_key: (canonical[class_key],) for class_key in class_spec.classes
            },
            first_token_ids={
                class_key: (canonical[class_key][0],)
                for class_key in class_spec.classes
            },
            first_token_text_by_id=first_text,
            candidate_text_by_class=decoded_candidates,
            terminal_token_ids=(),
        )
        protocol = BinaryChoiceProtocol(
            protocol_id=SINGLE_TOKEN_CHOICE_PROTOCOL_ID,
            candidates=decoded_candidates,
            server_requirements=self.server_requirements,
            use_structured_choice=False,
        )
        return PreparedBinaryStrategy(
            strategy_id=self.strategy_id,
            class_spec=class_spec,
            generation=generation,
            binding=binding,
            output_protocol=protocol,
            chat_context=chat_context,
            normalized_class_mass=False,
            require_generated_scored_agreement=(
                self.require_generated_scored_agreement
            ),
        )


class ScoreAuthoritativeSingleTokenLogprobStrategy(SingleTokenLogprobStrategy):
    """Score A/B from raw candidate logprobs while auditing generated choice."""

    strategy_id = SCORE_AUTHORITATIVE_SINGLE_TOKEN_LOGPROB_STRATEGY_ID
    require_generated_scored_agreement = False


class OutputLabelClassMassStrategy(ScoringStrategy):
    capabilities = PROBABILITY_CAPABILITIES
    server_requirements = CLASS_MASS_SERVER_REQUIREMENTS
    allow_sampling = False

    def prepare(
        self,
        *,
        tokenizer: Any,
        task: Any,
        chat_context: ChatPreparationContext,
    ) -> PreparedStrategy:
        if not isinstance(chat_context, ChatPreparationContext):
            raise TypeError("chat_context must be a ChatPreparationContext")
        class_spec = _read_class_spec(task)
        generation = _read_generation(task, allow_sampling=self.allow_sampling)
        output_labels = _read_output_labels(task, class_spec)
        canonical, valid, first_ids, first_text = _enumerate_output_label_tokenizations(
            tokenizer, output_labels
        )
        terminal = _structural_terminal_ids(tokenizer)
        required_tokens = {
            class_key: max(len(path) for path in paths) + len(terminal)
            for class_key, paths in valid.items()
        }
        over_limit = {
            class_key: count
            for class_key, count in required_tokens.items()
            if count > generation.max_tokens
        }
        if over_limit:
            raise StrategyConfigurationError(
                "candidate plus structural terminal exceeds generation.max_tokens: "
                f"{over_limit!r}"
            )
        binding = TokenizationBinding(
            canonical_token_ids=canonical,
            valid_tokenizations=valid,
            first_token_ids=first_ids,
            first_token_text_by_id=first_text,
            candidate_text_by_class=output_labels,
            terminal_token_ids=terminal,
        )
        protocol = BinaryChoiceProtocol(
            protocol_id=OUTPUT_LABEL_CHOICE_PROTOCOL_ID,
            candidates=output_labels,
            server_requirements=self.server_requirements,
            use_structured_choice=True,
        )
        return PreparedBinaryStrategy(
            strategy_id=self.strategy_id,
            class_spec=class_spec,
            generation=generation,
            binding=binding,
            output_protocol=protocol,
            chat_context=chat_context,
            normalized_class_mass=True,
            require_generated_scored_agreement=False,
        )


class TerminalBranchClassMassStrategy(OutputLabelClassMassStrategy):
    """Score the final constrained label after optional sampled reasoning."""

    strategy_id = TERMINAL_BRANCH_CLASS_MASS_STRATEGY_ID
    server_requirements = TERMINAL_CLASS_MASS_SERVER_REQUIREMENTS
    scoring_mode = TERMINAL_BRANCH_CLASS_MASS_SCORING
    allow_sampling = True

    def prepare(
        self,
        *,
        tokenizer: Any,
        task: Any,
        chat_context: ChatPreparationContext,
    ) -> PreparedStrategy:
        prepared = super().prepare(
            tokenizer=tokenizer,
            task=task,
            chat_context=chat_context,
        )
        raw_thinking = chat_context.chat_template_kwargs.get(
            "enable_thinking", False
        )
        if type(raw_thinking) is not bool:
            raise StrategyConfigurationError(
                "chat_template_kwargs.enable_thinking must be a boolean"
            )
        think_end_ids: tuple[int, ...] = ()
        if raw_thinking:
            try:
                encoded = tokenizer.encode("</think>", add_special_tokens=False)
            except Exception as exc:
                raise StrategyConfigurationError(
                    "tokenizer cannot encode the </think> boundary"
                ) from exc
            if not isinstance(encoded, list) or not encoded or any(
                isinstance(token_id, bool) or not isinstance(token_id, int)
                for token_id in encoded
            ):
                raise StrategyConfigurationError(
                    "tokenizer </think> encoding must be a non-empty integer list"
                )
            think_end_ids = tuple(encoded)
            decoded = tokenizer.decode(
                list(think_end_ids),
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            if decoded != "</think>":
                raise StrategyConfigurationError(
                    "tokenizer </think> token IDs do not decode exactly"
                )
        return replace(
            prepared,
            terminal_branch=True,
            thinking_enabled=raw_thinking,
            think_end_token_ids=think_end_ids,
        )
