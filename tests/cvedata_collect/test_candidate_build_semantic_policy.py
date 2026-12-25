from __future__ import annotations

from collections import UserDict
from typing import Any, Mapping

import pytest

from diagvul.collection.candidate_build.semantic_policy import (
    association_description_path_mismatch,
    dependency_bundle_commit_message,
    description_path_mismatch,
    extract_explicit_component_names,
    extract_explicit_function_names,
    extract_explicit_negative_scope_names,
    extract_explicit_program_paths,
    extract_explicit_source_paths,
    generic_fork_merge_commit_message,
    nonrepair_commit_message_issue,
    nonproduction_source_issue,
    source_path_risk_categories,
    source_path_is_bundled_dependency,
    symbol_is_explicitly_named,
    unchanged_block_symbol_is_named,
    vul_association_explicit_component_matches,
    vul_association_is_dependency_bundle,
    vul_association_negative_scope_issue,
    vul_association_neutral_alignment_callsite_issue,
    vul_association_nonexecutable_issue,
    vul_association_opaque_dependency_update_issue,
    vul_association_metadata_relevance_score,
    vul_association_metadata_sort_key,
)


GPAC_DASHER = (
    "A heap use-after-free in the dasher_process function "
    "(/filters/dasher.c) of GPAC Project/MP4Box before 26.02.0 allows "
    "attackers to cause a Denial of Service."
)
GPAC_AC4 = (
    "A NULL pointer dereference in the "
    "gf_ac4_pres_b_4_back_channels_present function "
    "(/media_tools/av_parsers.c) of GPAC Project/MP4Box allows attackers "
    "to cause a Denial of Service via a crafted AC4 file."
)
FAST_DDS = (
    "Fast DDS may overflow when the str_size value read by `readString` "
    "(called from `readBinaryProperty`) is modified."
)


def _association(
    *,
    cve_id: str,
    description: str,
    path: str,
    symbols: tuple[str, ...],
) -> UserDict[str, Any]:
    return UserDict(
        {
            "candidate_kind": "vul",
            "cve_id": cve_id,
            "repository": "https://github.com/example/project.git",
            "fix_commit": "a" * 40,
            "evidence_id": f"evidence:{cve_id}",
            "logical_task_id": f"task:{cve_id}",
            "group_index": 0,
            "old_path": path,
            "new_path": path,
            "metadata": UserDict({"description": description}),
            "blocks": [UserDict({"symbol": symbol}) for symbol in symbols],
        }
    )


def _change_association(*blocks: Mapping[str, Any]) -> UserDict[str, Any]:
    return UserDict(
        {
            "candidate_kind": "vul",
            "blocks": [UserDict(block) for block in blocks],
        }
    )


def _change_block(
    *,
    kind: str,
    before: str | None,
    after: str | None,
    symbol: str | None = None,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "symbol": symbol,
        "patch_seeded": before != after,
        "before_code": before,
        "after_code": after,
    }


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("test/blackbox/common/DatagramInjectionTransport.hpp", ("test",)),
        ("tests/benchmark/fuzz/example_demo_test.cpp", (
            "benchmark",
            "demo",
            "example",
            "fuzz",
            "test",
        )),
        ("tools/demos/player.c", ("demo",)),
        ("examples/minimal/sample_client.cc", ("example",)),
        ("src/BuiltinDataSerializationTests.cpp", ("test",)),
        ("src/LatencyBenchmark.cpp", ("benchmark",)),
        ("src/media_tools/av_parsers.c", ()),
        ("src/contest.c", ()),
        ("src/benchmarking.c", ()),
    ],
)
def test_source_path_risk_categories_are_explicit_and_canonical(
    path: str,
    expected: tuple[str, ...],
) -> None:
    assert source_path_risk_categories(path) == expected


def test_source_path_policy_rejects_non_posix_or_non_source_input() -> None:
    with pytest.raises(ValueError, match="POSIX"):
        source_path_risk_categories(r"tests\value.cpp")
    with pytest.raises(ValueError, match=r"C/C\+\+"):
        source_path_risk_categories("tests/value.py")


def test_nonproduction_source_issue_is_stable_and_reports_only_matching_paths() -> None:
    issue = nonproduction_source_issue(
        "src/value.cpp",
        "tests/fuzz/value_test.cpp",
    )
    assert issue == {
        "code": "nonproduction_source_path",
        "message": "C/C++ source is in an explicit non-production path category.",
        "review": False,
        "context": {
            "policy": "nonproduction_c_cpp_path_v2",
            "categories": ["fuzz", "test"],
            "paths": ["tests/fuzz/value_test.cpp"],
        },
    }
    assert nonproduction_source_issue(None, "src/value.cpp") is None
    assert nonproduction_source_issue(None, None) is None


@pytest.mark.parametrize(
    ("path", "expected_categories", "expected_bundled"),
    [
        ("deps/picotls/t/picotls.c", ("test",), True),
        ("contrib/libtests/pnggetset.c", ("test",), False),
        ("contrib/mod_sftp/fxp.c", (), False),
    ],
)
def test_test_roots_are_excluded_without_treating_contrib_as_vendor(
    path: str,
    expected_categories: tuple[str, ...],
    expected_bundled: bool,
) -> None:
    assert source_path_risk_categories(path) == expected_categories
    assert source_path_is_bundled_dependency(path) is expected_bundled


@pytest.mark.parametrize(
    "message",
    [
        (
            "Merge pull request #3311 from h2o/deps\n\n"
            "Update picotls and quicly"
        ),
        "chore(deps): bump foo",
        "Update dependencies",
        "Update bundled dependencies",
    ],
)
def test_dependency_bundle_message_accepts_explicit_update_or_roll(
    message: str,
) -> None:
    assert dependency_bundle_commit_message(message)


@pytest.mark.parametrize(
    "message",
    [
        "Fix quicly stream handling",
        "Merge commit abc123\n\nFix parser bounds check",
        "Update parser bounds check",
        "chore: fix security issue",
        "build: fix CVE",
        "Fix dependency handling by updating bounds",
    ],
)
def test_dependency_bundle_message_rejects_direct_repairs(
    message: str,
) -> None:
    assert not dependency_bundle_commit_message(message)


@pytest.mark.parametrize(
    "message",
    [
        "Merge commit from fork",
        "merge commit from fork\n\nFix parser bounds",
    ],
)
def test_generic_fork_merge_commit_message_recognizes_exact_subject(
    message: str,
) -> None:
    assert generic_fork_merge_commit_message(message)


@pytest.mark.parametrize(
    "message",
    [
        "Fix parser bounds",
        "Update dependencies",
        "Re-merge sorted ranges",
        "Merge pull request #42",
        "Merge branch 'security-fix'",
    ],
)
def test_generic_fork_merge_commit_message_rejects_other_subjects(
    message: str,
) -> None:
    assert not generic_fork_merge_commit_message(message)


def test_dependency_bundle_association_requires_path_and_message() -> None:
    association = _association(
        cve_id="CVE-2026-44452",
        description="A malformed SNI can trigger an out-of-bounds read.",
        path="deps/picotls/lib/picotls.c",
        symbols=("client_hello_decode_server_name",),
    )
    association["commit_message"] = (
        "Merge pull request #123\n\nUpdate picotls and quicly"
    )
    assert vul_association_is_dependency_bundle(association)

    association["commit_message"] = "Fix malformed SNI length validation"
    assert not vul_association_is_dependency_bundle(association)

    association["old_path"] = "lib/picotls.c"
    association["new_path"] = "lib/picotls.c"
    association["commit_message"] = "Update bundled dependencies"
    assert not vul_association_is_dependency_bundle(association)


@pytest.mark.parametrize(
    "subject",
    [
        "Docs: explain the parser",
        "doc(api): clarify return values",
        "Documentation(build): update examples",
    ],
)
def test_nonrepair_commit_message_excludes_explicit_documentation_subjects(
    subject: str,
) -> None:
    issue = nonrepair_commit_message_issue(subject)
    assert issue == {
        "code": "nonrepair_commit_message",
        "message": "Commit message explicitly identifies a non-repair change.",
        "review": False,
        "context": {
            "reason": "documentation_subject",
            "subject": subject,
            "policy": "nonrepair_commit_message_v1",
        },
    }


def test_nonrepair_commit_message_requires_phrase_in_body() -> None:
    message = "Refactor parser\n\nNo functional change intended."
    issue = nonrepair_commit_message_issue(message)
    assert issue is not None
    assert issue["context"] == {
        "reason": "no_functional_change_intended",
        "subject": "Refactor parser",
        "policy": "nonrepair_commit_message_v1",
    }
    assert nonrepair_commit_message_issue(
        "No functional change intended"
    ) is None
    assert nonrepair_commit_message_issue(
        "Refactor parser\n\nNo functional changes intended."
    ) is None
    assert nonrepair_commit_message_issue("Fix documentation: bounds check") is None


@pytest.mark.parametrize("message", ["", "  \n", "Fix parser\x00body", None])
def test_nonrepair_commit_message_strictly_validates_text(message: Any) -> None:
    with pytest.raises(ValueError, match="message"):
        nonrepair_commit_message_issue(message)


def test_nonexecutable_comment_only_is_string_safe_and_stable() -> None:
    association = _change_association(
        _change_block(
            kind="function",
            symbol="read_value",
            before=(
                'int read_value(void) { const char *marker = "/* data */"; '
                "return 1; } // old wording"
            ),
            after=(
                'int read_value(void) { const char *marker = "/* data */"; '
                "return 1; } // clearer wording"
            ),
        )
    )
    assert vul_association_nonexecutable_issue(association) == {
        "code": "nonexecutable_vul_change",
        "message": "Vulnerability association contains only non-executable changes.",
        "review": False,
        "context": {
            "category": "comment_only",
            "policy": "nonexecutable_vul_change_v3",
        },
    }

    string_change = _change_association(
        _change_block(
            kind="global",
            before='const char *marker = "/* old */";',
            after='const char *marker = "/* new */";',
        )
    )
    assert vul_association_nonexecutable_issue(string_change) is None


def test_nonexecutable_token_identical_formatting_only_is_explicit() -> None:
    association = _change_association(
        _change_block(
            kind="global",
            symbol="lenfix",
            before=(
                "static const code lenfix[2] = {\n"
                "        {96, 7, 0}, {0, 8, 80}\n"
                "    };"
            ),
            after=(
                "static const code lenfix[2] = {\n"
                "    {96, 7, 0}, {0, 8, 80}\n"
                "};"
            ),
        )
    )
    issue = vul_association_nonexecutable_issue(association)
    assert issue is not None
    assert issue["context"] == {
        "category": "formatting_only",
        "policy": "nonexecutable_vul_change_v3",
    }


def test_nonexecutable_token_change_is_not_formatting_only() -> None:
    association = _change_association(
        _change_block(
            kind="global",
            symbol="lenfix",
            before="static const int lenfix[1] = {1};",
            after="static const int lenfix[1] = {2};",
        )
    )
    assert vul_association_nonexecutable_issue(association) is None


def test_nonexecutable_formatting_preserves_preprocessor_line_boundaries() -> None:
    association = _change_association(
        _change_block(
            kind="preprocessor",
            symbol=None,
            before="#if FEATURE\nenable();\n#endif",
            after="#if\nFEATURE enable();\n#endif",
        )
    )
    assert vul_association_nonexecutable_issue(association) is None


def test_nonexecutable_function_declarations_and_using_are_explicit() -> None:
    declarations = _change_association(
        _change_block(
            kind="global",
            symbol="parse_value",
            before="extern bool parse_value(int value);",
            after="extern bool parse_value(const char *value);",
        ),
        _change_block(
            kind="global",
            symbol="release_value",
            before=None,
            after="void release_value(void);",
        ),
    )
    issue = vul_association_nonexecutable_issue(declarations)
    assert issue is not None
    assert issue["context"] == {
        "category": "function_declaration_only",
        "policy": "nonexecutable_vul_change_v3",
    }

    using_only = _change_association(
        _change_block(
            kind="type",
            symbol="StatefulReader",
            before="class StatefulReader {\npublic:\n};",
            after=(
                "class StatefulReader {\npublic:\n"
                "    using RTPSReader::reserve_cache;\n};"
            ),
        )
    )
    issue = vul_association_nonexecutable_issue(using_only)
    assert issue is not None
    assert issue["context"]["category"] == "using_declaration_only"


def test_nonexecutable_function_declaration_accepts_unnamed_typedef_parameter() -> None:
    association = _change_association(
        _change_block(
            kind="global",
            symbol="ipadm_addrobj2lif",
            before=None,
            after="extern int ipadm_addrobj2lif(ipadm_handle_t, iaflags_t);",
        )
    )
    issue = vul_association_nonexecutable_issue(association)
    assert issue is not None
    assert issue["context"] == {
        "category": "function_declaration_only",
        "policy": "nonexecutable_vul_change_v3",
    }


def test_nonexecutable_metadata_identifier_only_is_explicit() -> None:
    association = _change_association(
        _change_block(
            kind="macro",
            symbol="MOD_WRAP2_SQL_VERSION",
            before='#define MOD_WRAP2_SQL_VERSION "1.0"',
            after='#define MOD_WRAP2_SQL_VERSION "1.1"',
        )
    )
    issue = vul_association_nonexecutable_issue(association)
    assert issue is not None
    assert issue["context"] == {
        "category": "metadata_identifier_only",
        "policy": "nonexecutable_vul_change_v3",
    }


@pytest.mark.parametrize(
    ("kind", "symbol"),
    [
        ("global", "included_patches"),
        ("macro", "DBIXS_REVISION"),
        ("global", "deflate_copyright"),
        ("macro", "PERL_PATCHLEVEL"),
    ],
)
def test_nonexecutable_metadata_identifiers_cover_revision_and_patch_lists(
    kind: str,
    symbol: str,
) -> None:
    association = _change_association(
        _change_block(
            kind=kind,
            symbol=symbol,
            before="static const int value = 1;",
            after="static const int value = 2;",
        )
    )
    issue = vul_association_nonexecutable_issue(association)
    assert issue is not None
    assert issue["context"]["category"] == "metadata_identifier_only"


def test_nonexecutable_metadata_name_does_not_hide_executable_function() -> None:
    association = _change_association(
        _change_block(
            kind="function",
            symbol="check_version",
            before="int check_version(void) { return 1; }",
            after="int check_version(void) { return validate(); }",
        )
    )
    assert vul_association_nonexecutable_issue(association) is None


def test_nonexecutable_unused_signature_parameter_name_only_is_explicit() -> None:
    association = _change_association(
        _change_block(
            kind="method",
            symbol="HTTPCodec::HTTPCodec",
            before=(
                "HTTPCodec::HTTPCodec(TransportDirection direction, "
                "bool isUpstream) { setup(direction); }"
            ),
            after=(
                "HTTPCodec::HTTPCodec(TransportDirection direction, bool) "
                "{ setup(direction); }"
            ),
        )
    )
    issue = vul_association_nonexecutable_issue(association)
    assert issue is not None
    assert issue["context"] == {
        "category": "signature_parameter_name_only",
        "policy": "nonexecutable_vul_change_v3",
    }


def test_nonexecutable_unused_signature_parameter_rename_is_explicit() -> None:
    association = _change_association(
        _change_block(
            kind="function",
            symbol="configure",
            before="void configure(int old_name) { initialize(); }",
            after="void configure(int new_name) { initialize(); }",
        )
    )
    issue = vul_association_nonexecutable_issue(association)
    assert issue is not None
    assert issue["context"]["category"] == "signature_parameter_name_only"


def test_nonexecutable_signature_type_change_is_not_parameter_rename() -> None:
    association = _change_association(
        _change_block(
            kind="function",
            symbol="configure",
            before="void configure(OldType value) { initialize(); }",
            after="void configure(NewType value) { initialize(); }",
        )
    )
    assert vul_association_nonexecutable_issue(association) is None


@pytest.mark.parametrize(
    "block",
    [
        _change_block(
            kind="type",
            symbol="nexthop_grp",
            before="struct nexthop_grp { __u8 resvd1; };",
            after="struct nexthop_grp { __u8 weight_high; };",
        ),
        _change_block(
            kind="macro",
            symbol="INNER_LIMIT",
            before="#define INNER_LIMIT 8",
            after="#define INNER_LIMIT 16",
        ),
        _change_block(
            kind="type",
            symbol="SecurityGuard",
            before=(
                "class SecurityGuard { public: bool checkModule(const Path&); };"
            ),
            after=(
                "class SecurityGuard { public: bool checkModule(const Path&); "
                "String signer_subject() { return signer_subject_; } "
                "private: String signer_subject_; };"
            ),
        ),
        _change_block(
            kind="global",
            symbol="guard",
            before="SecurityGuard guard(old_config);",
            after="SecurityGuard guard(new_config);",
        ),
    ],
)
def test_nonexecutable_policy_keeps_executable_or_state_changes(
    block: Mapping[str, Any],
) -> None:
    assert vul_association_nonexecutable_issue(_change_association(block)) is None


def test_nonexecutable_policy_strictly_validates_vul_blocks() -> None:
    with pytest.raises(ValueError, match="candidate_kind"):
        vul_association_nonexecutable_issue(
            UserDict(
                {
                    "candidate_kind": "nonvul",
                    "blocks": [
                        _change_block(
                            kind="global",
                            before="void old_name(void);",
                            after="void new_name(void);",
                        )
                    ],
                }
            )
        )
    malformed = _change_block(
        kind="global",
        before="void old_name(void);",
        after="void new_name(void);",
    )
    malformed["patch_seeded"] = False
    with pytest.raises(ValueError, match="patch_seeded"):
        vul_association_nonexecutable_issue(_change_association(malformed))


def test_neutral_alignment_callsite_matches_real_reserve_migrations() -> None:
    association = _change_association(
        _change_block(
            kind="method",
            symbol="EDPSimple::processPersistentData",
            before=(
                "void processPersistentData() {\n"
                "    if (!reader.first->reserveCache(&change, length))\n"
                "        return;\n}"
            ),
            after=(
                "void processPersistentData() {\n"
                "    if (!reader.first->reserve_cache(length, 0, change))\n"
                "        return;\n}"
            ),
        )
    )
    assert vul_association_neutral_alignment_callsite_issue(association) == {
        "code": "neutral_alignment_callsite_vul",
        "message": (
            "Vulnerability association only migrates reserve-cache call sites "
            "to explicit zero alignment."
        ),
        "review": False,
        "context": {"policy": "neutral_alignment_callsite_vul_v1"},
    }

    alignment_only = _change_association(
        _change_block(
            kind="function",
            symbol="restore",
            before="reserve_cache(length, change);",
            after="reserve_cache(length, 0, change);",
        )
    )
    assert vul_association_neutral_alignment_callsite_issue(alignment_only)


@pytest.mark.parametrize(
    "block",
    [
        _change_block(
            kind="function",
            symbol="restore",
            before="reserveCache(&change, length);",
            after="reserve_cache(length, fragment_size, change);",
        ),
        _change_block(
            kind="function",
            symbol="restore",
            before="reserveCache(&change, length);",
            after="reserve_cache(length, compute_alignment(0), change);",
        ),
        _change_block(
            kind="function",
            symbol="restore",
            before="reserveCache(&change, length);",
            after="reserve_cache(length, 0, change); reset_state();",
        ),
        _change_block(
            kind="method",
            symbol="RTPSReader::reserve_cache",
            before=(
                "bool RTPSReader::reserve_cache(uint32_t size, Change*& change) "
                "{ return pool(change, size); }"
            ),
            after=(
                "bool RTPSReader::reserve_cache(uint32_t size, Change*& change) "
                "{ return reserve_cache(size, 0, change); }"
            ),
        ),
        _change_block(
            kind="function",
            symbol="restore",
            before="reserveCache(&change, length);",
            after="reserve_cache(length, 0, change);\nvalidate(change);",
        ),
    ],
)
def test_neutral_alignment_callsite_keeps_nonzero_implementation_or_other_work(
    block: Mapping[str, Any],
) -> None:
    assert (
        vul_association_neutral_alignment_callsite_issue(
            _change_association(block)
        )
        is None
    )


def test_extracts_only_explicit_function_spellings_in_occurrence_order() -> None:
    description = (
        "The dasher_process function calls parse_frame(). The method "
        "Reader::consume is affected; `quotedIdentifier` is only a field. "
        "A failure in the function allows termination."
    )
    assert extract_explicit_function_names(description) == (
        "dasher_process",
        "parse_frame",
        "Reader::consume",
    )
    assert extract_explicit_function_names(FAST_DDS) == ()


def test_extracts_verb_qualified_function_names_without_blanket_snake_case() -> None:
    description = (
        "Calling sc_compacttlv_find_tag with an empty buffer can over-read; "
        "sc_compacttlv_find_tag searches beyond the supplied length. "
        "The keep_ble_on option causes the transport to remain enabled."
    )
    assert extract_explicit_function_names(description) == (
        "sc_compacttlv_find_tag",
    )
    assert extract_explicit_function_names(
        "The keep_ble_on option causes the transport to remain enabled."
    ) == ()


def test_negative_scope_requires_identifier_like_exact_source_token() -> None:
    description = (
        "IPv4 is not affected in any release, whereas IPv6 route processing "
        "can overflow."
    )
    assert extract_explicit_negative_scope_names(description) == ("IPv4",)
    association = _association(
        cve_id="CVE-2026-0001",
        description=description,
        path="subsys/net/ip/route/route_ipv4.c",
        symbols=("net_route_ipv4_lookup",),
    )
    assert vul_association_negative_scope_issue(association) == {
        "code": "advisory_negative_scope_vul",
        "message": (
            "The CVE description explicitly states that this source scope "
            "is not affected."
        ),
        "review": False,
        "context": {
            "policy": "explicit_advisory_negative_scope_v1",
            "negative_scope_names": ["IPv4"],
            "matched_scope_names": ["IPv4"],
            "paths": ["subsys/net/ip/route/route_ipv4.c"],
            "symbols": ["net_route_ipv4_lookup"],
        },
    }

    association["old_path"] = "subsys/net/ip/route/route_ipv46.c"
    association["new_path"] = "subsys/net/ip/route/route_ipv46.c"
    association["blocks"] = [UserDict({"symbol": "net_route_ipv46_lookup"})]
    assert vul_association_negative_scope_issue(association) is None


@pytest.mark.parametrize(
    "description",
    [
        "The parser is not affected.",
        "IPv4 is not affected by unrelated configuration changes.",
        "An IPv4 parser is not affected when validation is enabled.",
    ],
)
def test_negative_scope_rejects_generic_or_loose_prose(description: str) -> None:
    assert extract_explicit_negative_scope_names(description) == ()


def test_opaque_dependency_update_requires_redundant_aggregate_evidence() -> None:
    description = (
        "Compress::Raw::Zlib includes a vendored version of zlib which has "
        "several vulnerabilities, including CVE-2026-27171 and CVE-2026-3381. "
        "The bundled dependency was updated to version 2.221."
    )
    association = _association(
        cve_id="CVE-2026-4176",
        description=description,
        path="cpan/Compress-Raw-Zlib/zlib-src/trees.c",
        symbols=("bi_reverse",),
    )
    association["commit_message"] = (
        "cpan/Compress-Raw-Zlib - Update to version 2.221\n\n"
        "Refresh zlib-src directory with upstream files"
    )
    issue = vul_association_opaque_dependency_update_issue(association)
    assert issue is not None
    assert issue["context"] == {
        "policy": "opaque_dependency_version_update_v1",
        "subject": "cpan/Compress-Raw-Zlib - Update to version 2.221",
        "advisory_cve_ids": ["CVE-2026-27171", "CVE-2026-3381"],
        "paths": ["cpan/Compress-Raw-Zlib/zlib-src/trees.c"],
    }


def test_opaque_dependency_update_keeps_specific_or_single_cve_repairs() -> None:
    base = (
        "The bundled zlib dependency has several vulnerabilities, including "
        "CVE-2026-27171 and CVE-2026-3381, and was updated to version 2.221."
    )
    association = _association(
        cve_id="CVE-2026-4176",
        description=base + " The function bi_reverse performs the repair.",
        path="vendor/zlib/trees.c",
        symbols=("bi_reverse",),
    )
    association["commit_message"] = "Update to version 2.221"
    assert vul_association_opaque_dependency_update_issue(association) is None

    association["metadata"]["description"] = (
        "The bundled zlib dependency has a vulnerability, CVE-2026-27171, "
        "and was updated to version 2.221."
    )
    assert vul_association_opaque_dependency_update_issue(association) is None


def test_extracts_gpac_source_paths_and_basename_with_sentence_punctuation() -> None:
    description = (
        f"{GPAC_DASHER} A related change is in src/isomedia/box_code_base.c. "
        "The basename helper.hpp is also named, but script.py is irrelevant."
    )
    assert extract_explicit_source_paths(description) == (
        "/filters/dasher.c",
        "src/isomedia/box_code_base.c",
        "helper.hpp",
    )


def test_symbol_matching_accepts_qualified_source_symbol_and_ac4_name() -> None:
    assert symbol_is_explicitly_named(GPAC_DASHER, "GPAC::dasher_process")
    assert symbol_is_explicitly_named(
        GPAC_AC4,
        "gf_ac4_pres_b_4_back_channels_present",
    )
    assert not symbol_is_explicitly_named(GPAC_AC4, "gf_odf_ac4_cfg_dsi_v1")


def test_unchanged_block_named_requires_real_unchanged_function_mapping() -> None:
    block = UserDict(
        {
            "kind": "method",
            "symbol": "GPAC::dasher_process",
            "patch_seeded": False,
            "before_code": "void GPAC::dasher_process() {}",
            "after_code": "void GPAC::dasher_process() {}",
        }
    )
    assert unchanged_block_symbol_is_named(GPAC_DASHER, block)
    block["after_code"] = "void GPAC::dasher_process() { stop(); }"
    with pytest.raises(ValueError, match="equal"):
        unchanged_block_symbol_is_named(GPAC_DASHER, block)


def test_description_path_mismatch_uses_repo_suffix_and_basename_semantics() -> None:
    assert not description_path_mismatch(
        GPAC_DASHER,
        ["src/filters/dasher.c"],
    )
    assert description_path_mismatch(
        GPAC_DASHER,
        ["applications/mp4box/filedump.c"],
    )
    assert not description_path_mismatch(
        GPAC_AC4,
        ["src/media_tools/av_parsers.c"],
    )
    assert description_path_mismatch(
        GPAC_AC4,
        ["src/odf/descriptors.c"],
    )
    assert not description_path_mismatch(
        "An integer overflow affects Fast DDS.",
        ["src/cpp/rtps/messages/CDRMessage.cpp"],
    )


def test_erlang_advisory_path_mismatches_collateral_c_source() -> None:
    description = (
        "The tftp_file module in lib/tftp/src/tftp_file.erl can enter an "
        "infinite loop on a malformed request."
    )
    assert extract_explicit_program_paths(description) == (
        "lib/tftp/src/tftp_file.erl",
    )
    assert extract_explicit_source_paths(description) == ()
    assert description_path_mismatch(
        description,
        ["erts/emulator/beam/io.c"],
    )


def test_program_path_extraction_does_not_treat_product_or_domain_as_source() -> None:
    assert extract_explicit_program_paths(
        "Node.js applications can consult pkg.go.dev documentation."
    ) == ()


def test_program_path_extraction_keeps_slash_qualified_erlang_path() -> None:
    assert extract_explicit_program_paths(
        "The vulnerable implementation is in /lib/ssh/src/ssh_transport.erl."
    ) == ("/lib/ssh/src/ssh_transport.erl",)


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("The package tftp_file.erl handles requests.", ()),
        ("The file tftp_file.erl handles requests.", ("tftp_file.erl",)),
        ("The path tftp_file.erl handles requests.", ("tftp_file.erl",)),
        ("The module named tftp_file.erl handles requests.", ("tftp_file.erl",)),
        ("The source `tftp_file.erl` handles requests.", ("tftp_file.erl",)),
        ("The vulnerable code is in `tftp_file.erl`.", ("tftp_file.erl",)),
    ],
)
def test_bare_non_cpp_program_path_requires_explicit_context(
    description: str,
    expected: tuple[str, ...],
) -> None:
    assert extract_explicit_program_paths(description) == expected


@pytest.mark.parametrize(
    "description",
    [
        "The affected file is src/Parser.c.",
        "The affected file is Parser.c.",
    ],
)
def test_git_source_path_matching_is_case_sensitive(description: str) -> None:
    assert description_path_mismatch(description, ["src/parser.c"])


@pytest.mark.parametrize(
    ("description", "path", "symbol", "expected"),
    [
        (
            "Pillow ImageCms may access memory out of bounds.",
            "src/_imagingcms.c",
            "_imagingcms_init",
            ("ImageCms",),
        ),
        (
            "Pillow ImageCms may access memory out of bounds.",
            "src/_imagingft.c",
            "_imagingft_init",
            (),
        ),
        (
            "The protocomm_ble transport has a use-after-free.",
            "components/protocomm/src/transports/protocomm_ble.c",
            "protocomm_ble_start",
            ("protocomm_ble",),
        ),
        (
            "The protocomm_ble transport has a use-after-free.",
            "components/bt/common.c",
            "simple_ble_start",
            (),
        ),
        (
            "A slow-consumer callback can retain an invalid buffer.",
            "src/http/codec/HTTPCodec.cpp",
            "HTTPCodec::onSlowConsumer",
            ("slow-consumer",),
        ),
        (
            "A slow-consumer callback can retain an invalid buffer.",
            "src/http/codec/HTTPCodec.cpp",
            "HTTPCodec::onHeaders",
            (),
        ),
    ],
)
def test_explicit_component_matches_only_relevant_path_or_symbol(
    description: str,
    path: str,
    symbol: str,
    expected: tuple[str, ...],
) -> None:
    association = _association(
        cve_id="CVE-2026-0001",
        description=description,
        path=path,
        symbols=(symbol,),
    )
    assert vul_association_explicit_component_matches(association) == expected


def test_component_extraction_ignores_generic_hyphenated_weakness() -> None:
    assert extract_explicit_component_names(
        "The protocomm_ble slow-consumer path has a use-after-free."
    ) == ("protocomm_ble", "slow-consumer")


def test_association_path_mismatch_accepts_general_mapping() -> None:
    association = _association(
        cve_id="CVE-2025-60483",
        description=GPAC_AC4,
        path="src/odf/descriptors.c",
        symbols=("gf_odf_ac4_cfg_dsi_v1",),
    )
    assert association_description_path_mismatch(association)


def test_metadata_relevance_prefers_fast_dds_named_symbol_over_test_helper() -> None:
    production = _association(
        cve_id="CVE-2025-62601",
        description=FAST_DDS,
        path="src/cpp/rtps/messages/CDRMessage.cpp",
        symbols=("CDRMessage::readString", "CDRMessage::readBinaryProperty"),
    )
    test_helper = _association(
        cve_id="CVE-2025-62601",
        description=FAST_DDS,
        path="test/blackbox/common/DatagramInjectionTransport.hpp",
        symbols=("DatagramInjectionTransport::deliver_datagram",),
    )
    assert vul_association_metadata_relevance_score(production) > (
        vul_association_metadata_relevance_score(test_helper)
    )


def test_metadata_relevance_and_sort_prefer_matching_gpac_advisory() -> None:
    relevant = _association(
        cve_id="CVE-2025-60486",
        description=GPAC_DASHER,
        path="src/filters/dasher.c",
        symbols=("dasher_process",),
    )
    ancillary = _association(
        cve_id="CVE-2025-60483",
        description=GPAC_AC4,
        path="src/filters/dasher.c",
        symbols=("dasher_process",),
    )
    assert vul_association_metadata_relevance_score(relevant) > (
        vul_association_metadata_relevance_score(ancillary)
    )
    assert sorted(
        [ancillary, relevant],
        key=vul_association_metadata_sort_key,
    )[0] is relevant


def test_metadata_sort_key_has_canonical_identity_tie_break() -> None:
    first = _association(
        cve_id="CVE-2026-0001",
        description="An integer overflow affects the parser.",
        path="src/parser.c",
        symbols=("parse_value",),
    )
    second = _association(
        cve_id="CVE-2026-0002",
        description="An integer overflow affects the parser.",
        path="src/parser.c",
        symbols=("parse_value",),
    )
    assert vul_association_metadata_sort_key(first) < (
        vul_association_metadata_sort_key(second)
    )


def test_association_score_fails_closed_on_missing_metadata() -> None:
    with pytest.raises(ValueError, match="metadata"):
        vul_association_metadata_relevance_score(
            UserDict(
                {
                    "candidate_kind": "vul",
                    "old_path": "src/value.c",
                    "blocks": [{"symbol": "value"}],
                }
            )
        )
