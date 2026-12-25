from __future__ import annotations

import difflib
import unittest

from diagvul.collection.source.extract import ExtractionError
from diagvul.collection.source.extract import (
    extract_candidate_inventory,
    extract_candidate_inventory_isolated,
)


def _patch(before: str, after: str, *, context: int = 0) -> str:
    return "\n".join(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile="a/sample.cpp",
            tofile="b/sample.cpp",
            n=context,
            lineterm="",
        )
    )


class CandidateInventoryTest(unittest.TestCase):
    def test_nonvul_inventory_exposes_only_resolved_direct_call_edges(self) -> None:
        before = """\
int external(void);
int anchor(void) { return 1; }
int direct(void) { return anchor(); }
int second(void) { return direct(); }
int mention(void) { return puts("anchor()"); /* direct(); */ }
int external_caller(void) { return external(); }
int through_pointer(int (*callback)(void)) { return callback(); }
int changed(void) { return 0; }
"""
        after = before.replace("int changed(void) { return 0; }", "int changed(void) { return 1; }")

        inventory = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="c",
            patch=_patch(before, after),
        )

        symbols_by_id = {
            block.block_id: block.symbol for block in inventory.nonvul_blocks
        }
        edges = {
            (
                symbols_by_id[edge.caller_block_id],
                symbols_by_id[edge.callee_block_id],
                edge.call_spelling,
            )
            for edge in inventory.nonvul_call_edges
        }
        self.assertEqual(
            edges,
            {
                ("direct", "anchor", "anchor"),
                ("second", "direct", "direct"),
            },
        )
        direct_calls = {
            item.caller_symbol: item.direct_call_spellings
            for item in inventory.nonvul_direct_calls
        }
        self.assertEqual(
            direct_calls,
            {
                "anchor": (),
                "direct": ("anchor",),
                "second": ("direct",),
                "mention": ("puts",),
                "external_caller": ("external",),
                "through_pointer": (),
            },
        )

    def test_trivia_hunk_does_not_poison_independent_code_hunk(self) -> None:
        before = """\
int good(void)
{
    return 1;
}

// old explanation
"""
        after = before.replace("return 1;", "return 2;").replace(
            "old explanation", "new explanation"
        )

        outcome = extract_candidate_inventory_isolated(
            before_source=before,
            after_source=after,
            language="c",
            patch=_patch(before, after),
        )

        self.assertEqual(outcome.issues, ())
        self.assertEqual(len(outcome.inventory.vulnerability_groups), 1)
        self.assertEqual(
            {block.symbol for block in outcome.inventory.vulnerability_groups[0].blocks},
            {"good"},
        )

    def test_isolated_unmapped_hunk_keeps_independent_group_but_strict_rejects(
        self,
    ) -> None:
        before = """\
namespace old_name {}

int good()
{
    return 1;
}
"""
        after = before.replace("old_name", "new_name").replace(
            "return 1;", "return 2;"
        )
        patch = _patch(before, after)

        with self.assertRaises(ExtractionError) as raised:
            extract_candidate_inventory(
                before_source=before,
                after_source=after,
                language="cpp",
                patch=patch,
            )
        self.assertEqual(raised.exception.code, "unmapped_changed_line")

        outcome = extract_candidate_inventory_isolated(
            before_source=before,
            after_source=after,
            language="cpp",
            patch=patch,
        )

        self.assertEqual(
            [
                {block.symbol for block in group.blocks}
                for group in outcome.inventory.vulnerability_groups
            ],
            [{"good"}],
        )
        self.assertEqual(len(outcome.issues), 1)
        issue = outcome.issues[0]
        self.assertEqual((issue.code, issue.scope), ("unmapped_changed_line", "hunk"))
        self.assertEqual(issue.hunk_indices, (0,))
        self.assertEqual(
            issue.to_review_dict()["context"]["hunk_indices"],  # type: ignore[index]
            [0],
        )

    def test_bad_line_in_same_hunk_quarantines_the_whole_hunk(self) -> None:
        before = """\
namespace old_name {}

int good()
{
    return 1;
}
"""
        after = before.replace("old_name", "new_name").replace(
            "return 1;", "return 2;"
        )

        outcome = extract_candidate_inventory_isolated(
            before_source=before,
            after_source=after,
            language="cpp",
            patch=_patch(before, after, context=3),
        )

        self.assertEqual(outcome.inventory.vulnerability_groups, ())
        self.assertEqual(len(outcome.issues), 1)
        self.assertEqual(outcome.issues[0].hunk_indices, (0,))

    def test_rejected_namespace_hunk_quarantines_contained_function(self) -> None:
        before = """\
namespace old_name {

int good()
{
    int padding = 0;
    int more_padding = padding;
    return more_padding + 1;
}

}
"""
        after = before.replace("old_name", "new_name").replace(
            "more_padding + 1", "more_padding + 2"
        )

        outcome = extract_candidate_inventory_isolated(
            before_source=before,
            after_source=after,
            language="cpp",
            patch=_patch(before, after),
        )

        self.assertEqual(outcome.inventory.vulnerability_groups, ())
        self.assertEqual(
            [(issue.code, issue.scope) for issue in outcome.issues],
            [
                ("unmapped_changed_line", "hunk"),
                ("component_intersects_rejected_hunk", "component"),
            ],
        )

    def test_bad_namespace_sibling_does_not_poison_independent_function(self) -> None:
        before = """\
namespace N {
int bad(int value)
{
    return value + ;
}

int good(void)
{
    return 1;
}
}
"""
        after = before.replace("value + ;", "value - ;").replace(
            "return 1;", "return 2;"
        )

        outcome = extract_candidate_inventory_isolated(
            before_source=before,
            after_source=after,
            language="cpp",
            patch=_patch(before, after),
        )

        self.assertEqual(
            [
                {block.symbol for block in group.blocks}
                for group in outcome.inventory.vulnerability_groups
            ],
            [{"good"}],
        )
        self.assertEqual(
            [(issue.code, issue.scope) for issue in outcome.issues],
            [("changed_line_parse_error", "hunk")],
        )

    def test_bad_class_sibling_does_not_poison_independent_method(self) -> None:
        before = """\
class Example {
public:
    int bad(int value)
    {
        return value + ;
    }

    int good(void)
    {
        return 1;
    }
};
"""
        after = before.replace("value + ;", "value - ;").replace(
            "return 1;", "return 2;"
        )

        outcome = extract_candidate_inventory_isolated(
            before_source=before,
            after_source=after,
            language="cpp",
            patch=_patch(before, after),
        )

        self.assertEqual(len(outcome.inventory.vulnerability_groups), 1)
        self.assertEqual(
            {
                block.symbol.rsplit("::", 1)[-1]
                for block in outcome.inventory.vulnerability_groups[0].blocks
                if block.symbol
            },
            {"good"},
        )
        self.assertEqual(
            [(issue.code, issue.scope) for issue in outcome.issues],
            [("changed_line_parse_error", "hunk")],
        )

    def test_failed_dependency_component_does_not_drop_independent_group(self) -> None:
        before = """\
int alpha(void)
{
    return 1;
}

int callee(int value)
{
    return value + ;
}

int spacer(void)
{
    return 0;
}

int caller(int value)
{
    return callee(value) + 1;
}
"""
        after = before.replace("return 1;", "return 2;", 1).replace(
            "value + ;", "value - ;"
        ).replace("callee(value) + 1", "callee(value) + 2")

        outcome = extract_candidate_inventory_isolated(
            before_source=before,
            after_source=after,
            language="c",
            patch=_patch(before, after),
        )

        self.assertEqual(
            [
                {block.symbol for block in group.blocks}
                for group in outcome.inventory.vulnerability_groups
            ],
            [{"alpha"}],
        )
        self.assertEqual(
            [(issue.code, issue.scope, issue.hunk_indices) for issue in outcome.issues],
            [
                ("changed_line_parse_error", "hunk", (1,)),
                ("dependency_block_parse_error", "component", (2,)),
            ],
        )
        self.assertEqual(
            {block.symbol for block in outcome.inventory.nonvul_blocks},
            {"spacer"},
        )

    def test_comment_or_whitespace_only_patch_cannot_seed_source(self) -> None:
        before = """\
#ifndef SAMPLE_H
#define SAMPLE_H
// old explanation
int safe(void) { return 0; }
#endif
"""
        variants = (
            before.replace("// old explanation", "// revised explanation"),
            before.replace(
                "// old explanation\nint safe",
                "// old explanation\n\nint safe",
            ),
        )

        for after in variants:
            with self.subTest(after=after):
                with self.assertRaises(ExtractionError) as raised:
                    extract_candidate_inventory(
                        before_source=before,
                        after_source=after,
                        language="c",
                        patch=_patch(before, after, context=3),
                    )
                self.assertEqual(raised.exception.code, "no_semantic_changed_line")

    def test_cve_2024_14040_header_guard_extracts_struct_and_helper_only(
        self,
    ) -> None:
        before = """\
#ifndef _UAPI_LINUX_NEXTHOP_H
#define _UAPI_LINUX_NEXTHOP_H

struct nhmsg {
    unsigned char nh_family;
};

struct nexthop_grp {
    __u32 id;       /* nexthop id - must exist */
    __u8 weight;    /* weight of this nexthop */
    __u8 resvd1;
    __u16 resvd2;
};

enum {
    NEXTHOP_GRP_TYPE_MPATH,
};

#endif
"""
        after = before.replace(
            "    __u8 resvd1;",
            "    __u8 weight_high;  /* high order bits of weight */",
        ).replace(
            "\nenum {",
            """
static inline __u16 nexthop_grp_weight(const struct nexthop_grp *entry)
{
    return ((entry->weight_high << 8) | entry->weight) + 1;
}

enum {""",
        )

        inventory = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="cpp",
            patch=_patch(before, after, context=3),
        )

        self.assertEqual(len(inventory.vulnerability_groups), 1)
        group = inventory.vulnerability_groups[0]
        self.assertEqual(
            [(block.kind.value, block.symbol) for block in group.blocks],
            [("type", "nexthop_grp"), ("function", "nexthop_grp_weight")],
        )
        self.assertTrue(all(block.kind.value != "preprocessor" for block in group.blocks))
        self.assertIn("__u8 resvd1;", group.blocks[0].before_code)
        self.assertIn("__u8 weight_high;", group.blocks[0].after_code)
        self.assertIsNone(group.blocks[1].before_code)
        self.assertIn("static inline __u16", group.blocks[1].after_code)
        self.assertEqual(len(group.before_changed_lines), 1)
        self.assertEqual(len(group.after_changed_lines), 5)

    def test_struct_type_uses_do_not_become_dependencies_or_join_groups(
        self,
    ) -> None:
        before = """\
static int first_helper(int value)
{
    return value;
}

static int carrier_a(struct inode *node)
{
    return node != 0;
}

static int carrier_client(struct nfs_client *client)
{
    return client != 0;
}

int first(struct nfs4_state *state)
{
    return first_helper(state->inode->flags + (state->nfs_client != 0)) + 1;
}

static int second_helper(int value)
{
    return value;
}

static int carrier_b(struct inode *node)
{
    return node != 0;
}

int second(struct nfs_data *data)
{
    return second_helper(data->inode->flags) + 2;
}
"""
        after = before.replace(
            ")) + 1;", ")) + 10;"
        ).replace(
            "flags) + 2;", "flags) + 20;"
        )
        patch = _patch(before, after)

        isolated = extract_candidate_inventory_isolated(
            before_source=before,
            after_source=after,
            language="c",
            patch=patch,
        )
        self.assertEqual(isolated.issues, ())

        inventories = (
            (
                "strict",
                extract_candidate_inventory(
                    before_source=before,
                    after_source=after,
                    language="c",
                    patch=patch,
                ),
            ),
            ("isolated", isolated.inventory),
        )

        for api_name, inventory in inventories:
            with self.subTest(api=api_name):
                self.assertEqual(
                    [
                        {block.symbol for block in group.blocks}
                        for group in inventory.vulnerability_groups
                    ],
                    [
                        {"first_helper", "first"},
                        {"second_helper", "second"},
                    ],
                )

                for group in inventory.vulnerability_groups:
                    self.assertTrue(
                        all(block.kind.value == "function" for block in group.blocks)
                    )
                    seeded = [block for block in group.blocks if block.patch_seeded]
                    dependencies = [
                        block for block in group.blocks if not block.patch_seeded
                    ]
                    self.assertEqual(len(seeded), 1)
                    self.assertEqual(len(dependencies), 1)
                    self.assertEqual(
                        dependencies[0].dependency_of,
                        (seeded[0].block_id,),
                    )

                self.assertEqual(
                    {block.symbol for block in inventory.nonvul_blocks},
                    {"carrier_a", "carrier_client", "carrier_b"},
                )

                all_blocks = [
                    block
                    for group in inventory.vulnerability_groups
                    for block in group.blocks
                ]
                self.assertEqual(
                    len(all_blocks),
                    len({block.block_id for block in all_blocks}),
                )

                for range_field in ("before_range", "after_range"):
                    ranges = sorted(
                        (
                            getattr(block, range_field)
                            for block in all_blocks
                            if getattr(block, range_field) is not None
                        ),
                        key=lambda value: (value.start_line, value.end_line),
                    )
                    self.assertTrue(
                        all(
                            left.end_line < right.start_line
                            for left, right in zip(ranges, ranges[1:])
                        )
                    )

    def test_header_guard_inner_macro_is_a_macro_not_the_whole_guard(self) -> None:
        before = """\
#ifndef SAMPLE_H
#define SAMPLE_H

#define INNER_LIMIT 8

#endif
"""
        after = before.replace("INNER_LIMIT 8", "INNER_LIMIT 16")

        inventory = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="c",
            patch=_patch(before, after, context=3),
        )

        self.assertEqual(len(inventory.vulnerability_groups), 1)
        blocks = inventory.vulnerability_groups[0].blocks
        self.assertEqual(len(blocks), 1)
        self.assertEqual((blocks[0].kind.value, blocks[0].symbol), ("macro", "INNER_LIMIT"))
        self.assertEqual(blocks[0].before_code.rstrip("\n"), "#define INNER_LIMIT 8")
        self.assertEqual(blocks[0].after_code.rstrip("\n"), "#define INNER_LIMIT 16")

    def test_shared_dependency_does_not_merge_separate_hunks_and_is_not_nonvul(
        self,
    ) -> None:
        before = """\
static int shared(int value)
{
    return value;
}

static int first(int value)
{
    return shared(value) + 1;
}

static int unrelated(void)
{
    return 7;
}

static int second(int value)
{
    return shared(value) + 2;
}
"""
        after = before.replace(
            "return shared(value) + 1;", "return shared(value) + 10;"
        ).replace("return shared(value) + 2;", "return shared(value) + 20;")

        inventory = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="c",
            patch=_patch(before, after),
        )

        self.assertEqual(len(inventory.vulnerability_groups), 2)
        self.assertEqual(
            [
                {block.symbol for block in group.blocks}
                for group in inventory.vulnerability_groups
            ],
            [{"shared", "first"}, {"shared", "second"}],
        )
        for group in inventory.vulnerability_groups:
            dependency = next(block for block in group.blocks if block.symbol == "shared")
            self.assertFalse(dependency.patch_seeded)
            self.assertEqual(len(dependency.dependency_of), 1)
        self.assertEqual(
            {block.symbol for block in inventory.nonvul_blocks}, {"unrelated"}
        )
        self.assertEqual(
            [len(group.before_changed_lines) for group in inventory.vulnerability_groups],
            [1, 1],
        )
        self.assertEqual(
            [len(group.after_changed_lines) for group in inventory.vulnerability_groups],
            [1, 1],
        )

    def test_struct_uses_are_not_type_dependencies_or_group_connectors(self) -> None:
        before = """\
struct inode;
struct nfs_client;
struct context;

int first_helper(int value)
{
    return value;
}

int carrier_a(struct inode *inode)
{
    return inode != 0;
}

int carrier_client(struct nfs_client *client)
{
    return client != 0;
}

int first(struct context *ctx)
{
    return first_helper(ctx->inode != 0) + (ctx->nfs_client != 0);
}

int second_helper(int value)
{
    return value;
}

int carrier_b(struct inode *inode)
{
    return inode == 0;
}

int second(struct context *ctx)
{
    return second_helper(ctx->inode != 0);
}
"""
        after = before.replace(
            "return first_helper(ctx->inode != 0) + (ctx->nfs_client != 0);",
            "return first_helper(ctx->inode == 0) + (ctx->nfs_client != 0);",
        ).replace(
            "return second_helper(ctx->inode != 0);",
            "return second_helper(ctx->inode == 0);",
        )
        patch = _patch(before, after)

        strict = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="c",
            patch=patch,
        )
        isolated = extract_candidate_inventory_isolated(
            before_source=before,
            after_source=after,
            language="c",
            patch=patch,
        )
        self.assertEqual(isolated.issues, ())

        for inventory in (strict, isolated.inventory):
            with self.subTest(api=type(inventory).__name__):
                self.assertEqual(len(inventory.vulnerability_groups), 2)
                self.assertEqual(
                    [
                        {block.symbol for block in group.blocks}
                        for group in inventory.vulnerability_groups
                    ],
                    [
                        {"first_helper", "first"},
                        {"second_helper", "second"},
                    ],
                )
                self.assertTrue(
                    all(
                        block.kind.value == "function"
                        for group in inventory.vulnerability_groups
                        for block in group.blocks
                    )
                )
                self.assertEqual(
                    {block.symbol for block in inventory.nonvul_blocks},
                    {"carrier_a", "carrier_client", "carrier_b"},
                )
                for group in inventory.vulnerability_groups:
                    self.assertEqual(
                        len(group.blocks),
                        len({block.block_id for block in group.blocks}),
                    )
                    for side in ("before", "after"):
                        ranges = sorted(
                            (
                                getattr(block, f"{side}_range")
                                for block in group.blocks
                                if getattr(block, f"{side}_range") is not None
                            ),
                            key=lambda line_range: (
                                line_range.start_line,
                                line_range.end_line,
                            ),
                        )
                        self.assertTrue(
                            all(
                                left.end_line < right.start_line
                                for left, right in zip(ranges, ranges[1:])
                            )
                        )

    def test_ambiguous_overload_is_not_guessed_as_dependency(self) -> None:
        before = """\
int helper(int value)
{
    return value;
}

double helper(double value)
{
    return value;
}

int changed(void)
{
    return helper(1) + 1;
}
"""
        after = before.replace("return helper(1) + 1;", "return helper(1) + 2;")

        inventory = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="cpp",
            patch=_patch(before, after),
        )

        self.assertEqual(len(inventory.vulnerability_groups), 1)
        self.assertEqual(
            [
                (block.symbol, block.patch_seeded)
                for block in inventory.vulnerability_groups[0].blocks
            ],
            [("changed", True)],
        )

    def test_ambiguous_overload_does_not_connect_changed_caller_seed(self) -> None:
        before = """\
int helper(int value)
{
    return value;
}

double helper(double value)
{
    return value + 1.0;
}

int spacer(void)
{
    return 0;
}

int caller(void)
{
    return helper(1) + 1;
}
"""
        after = before.replace("return value + 1.0;", "return value + 2.0;").replace(
            "return helper(1) + 1;",
            "return helper(1) + 2;",
        )

        inventory = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="cpp",
            patch=_patch(before, after),
        )

        self.assertEqual(
            [
                [(block.symbol, block.patch_seeded) for block in group.blocks]
                for group in inventory.vulnerability_groups
            ],
            [[("helper", True)], [("caller", True)]],
        )
        self.assertEqual(
            {block.symbol for block in inventory.nonvul_blocks}, {"spacer"}
        )

    def test_qualified_call_does_not_fall_back_to_unrelated_basename(self) -> None:
        before = """\
namespace B {
int helper(void)
{
    return 0;
}
}

int changed(void)
{
    return A::helper() + 1;
}
"""
        after = before.replace("return A::helper() + 1;", "return A::helper() + 2;")

        inventory = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="cpp",
            patch=_patch(before, after),
        )

        self.assertEqual(
            [
                (block.symbol, block.patch_seeded)
                for block in inventory.vulnerability_groups[0].blocks
            ],
            [("changed", True)],
        )

    def test_qualified_value_does_not_fall_back_to_unrelated_basename(self) -> None:
        before = """\
namespace B {
int limit = 7;
}

int changed(void)
{
    return A::limit + 1;
}
"""
        after = before.replace("return A::limit + 1;", "return A::limit + 2;")

        inventory = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="cpp",
            patch=_patch(before, after),
        )

        self.assertEqual(
            [
                (block.symbol, block.patch_seeded)
                for block in inventory.vulnerability_groups[0].blocks
            ],
            [("changed", True)],
        )

    def test_qualified_call_does_not_merge_unrelated_changed_seed(self) -> None:
        before = """\
namespace B {
int helper(void)
{
    return 1;
}
}

int spacer(void)
{
    return 0;
}

int changed(void)
{
    return A::helper() + 1;
}
"""
        after = before.replace("return 1;", "return 2;", 1).replace(
            "return A::helper() + 1;",
            "return A::helper() + 2;",
        )

        inventory = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="cpp",
            patch=_patch(before, after),
        )

        self.assertEqual(
            [
                {block.symbol for block in group.blocks}
                for group in inventory.vulnerability_groups
            ],
            [{"helper"}, {"changed"}],
        )

    def test_qualified_nonvul_call_edge_does_not_fall_back_to_basename(self) -> None:
        before = """\
namespace B {
int helper(void)
{
    return 0;
}
}

int caller(void)
{
    return A::helper();
}

int changed(void)
{
    return 1;
}
"""
        after = before.replace("return 1;", "return 2;")

        inventory = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="cpp",
            patch=_patch(before, after),
        )

        self.assertEqual(
            {block.symbol for block in inventory.nonvul_blocks},
            {"helper", "caller"},
        )
        self.assertEqual(inventory.nonvul_call_edges, ())

    def test_field_name_does_not_resolve_to_same_named_function(self) -> None:
        before = """\
struct context;

int inode(void)
{
    return 0;
}

int changed(struct context *ctx)
{
    return ctx->inode + 1;
}
"""
        after = before.replace("return ctx->inode + 1;", "return ctx->inode + 2;")

        inventory = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="c",
            patch=_patch(before, after),
        )

        self.assertEqual(
            {block.symbol for block in inventory.vulnerability_groups[0].blocks},
            {"changed"},
        )
        self.assertEqual(
            {block.symbol for block in inventory.nonvul_blocks},
            {"inode"},
        )

    def test_member_call_does_not_resolve_to_same_named_free_function(self) -> None:
        before = """\
struct operations;

int helper(void)
{
    return 0;
}

int changed(struct operations *ops)
{
    return ops->helper() + 1;
}
"""
        after = before.replace(
            "return ops->helper() + 1;",
            "return ops->helper() + 2;",
        )

        inventory = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="cpp",
            patch=_patch(before, after),
        )

        self.assertEqual(
            {block.symbol for block in inventory.vulnerability_groups[0].blocks},
            {"changed"},
        )
        self.assertEqual(
            {block.symbol for block in inventory.nonvul_blocks},
            {"helper"},
        )

    def test_unique_concrete_type_definition_can_be_dependency(self) -> None:
        before = """\
struct context {
    int value;
};

int changed(struct context *ctx)
{
    return ctx->value + 1;
}
"""
        after = before.replace("return ctx->value + 1;", "return ctx->value + 2;")

        inventory = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="c",
            patch=_patch(before, after),
        )

        self.assertEqual(
            [
                (block.kind.value, block.symbol, block.patch_seeded)
                for block in inventory.vulnerability_groups[0].blocks
            ],
            [("type", "context", False), ("function", "changed", True)],
        )

    def test_same_line_dependencies_are_quarantined_before_rendering(self) -> None:
        before = """\
int first_global = 1; int second_global = 2;

int changed(void)
{
    return first_global + second_global + 1;
}
"""
        after = before.replace(
            "return first_global + second_global + 1;",
            "return first_global + second_global + 2;",
        )
        patch = _patch(before, after)

        with self.assertRaises(ExtractionError) as raised:
            extract_candidate_inventory(
                before_source=before,
                after_source=after,
                language="c",
                patch=patch,
            )
        self.assertEqual(raised.exception.code, "overlapping_render_ranges")

        isolated = extract_candidate_inventory_isolated(
            before_source=before,
            after_source=after,
            language="c",
            patch=patch,
        )
        self.assertEqual(isolated.inventory.vulnerability_groups, ())
        self.assertEqual(
            [(issue.code, issue.scope) for issue in isolated.issues],
            [("overlapping_render_ranges", "component")],
        )

    def test_same_hunk_connects_independent_seed_functions(self) -> None:
        before = """\
int alpha(void) { return 1; }
int beta(void) { return 2; }
"""
        after = """\
int alpha(void) { return 10; }
int beta(void) { return 20; }
"""

        inventory = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="c",
            patch=_patch(before, after, context=3),
        )

        self.assertEqual(len(inventory.vulnerability_groups), 1)
        self.assertEqual(
            {block.symbol for block in inventory.vulnerability_groups[0].blocks},
            {"alpha", "beta"},
        )

    def test_independent_hunks_remain_separate_groups(self) -> None:
        before = """\
int alpha(void)
{
    return 1;
}

int untouched(void)
{
    return 0;
}

int beta(void)
{
    return 2;
}
"""
        after = before.replace("return 1;", "return 10;").replace(
            "return 2;", "return 20;"
        )

        inventory = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="c",
            patch=_patch(before, after),
        )

        self.assertEqual(len(inventory.vulnerability_groups), 2)
        self.assertEqual(
            [
                {block.symbol for block in group.blocks}
                for group in inventory.vulnerability_groups
            ],
            [{"alpha"}, {"beta"}],
        )
        self.assertEqual(
            {block.symbol for block in inventory.nonvul_blocks}, {"untouched"}
        )

    def test_direct_seed_reference_connects_separate_hunks(self) -> None:
        before = """\
int callee(int value)
{
    return value + 1;
}

int spacer(void)
{
    return 0;
}

int caller(int value)
{
    return callee(value) + 1;
}
"""
        after = before.replace("return value + 1;", "return value + 2;").replace(
            "return callee(value) + 1;", "return callee(value) + 2;"
        )

        inventory = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="c",
            patch=_patch(before, after),
        )

        self.assertEqual(len(inventory.vulnerability_groups), 1)
        self.assertEqual(
            {block.symbol for block in inventory.vulnerability_groups[0].blocks},
            {"callee", "caller"},
        )
        self.assertEqual(
            {block.symbol for block in inventory.nonvul_blocks}, {"spacer"}
        )

    def test_changed_global_reference_connects_separate_hunks(self) -> None:
        before = """\
static int limit = 10;

int spacer(void)
{
    return 0;
}

int check(int value)
{
    return value < limit;
}
"""
        after = before.replace("limit = 10", "limit = 20").replace(
            "value < limit", "value <= limit"
        )

        inventory = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="c",
            patch=_patch(before, after),
        )

        self.assertEqual(len(inventory.vulnerability_groups), 1)
        self.assertEqual(
            [
                (block.kind.value, block.symbol, block.patch_seeded)
                for block in inventory.vulnerability_groups[0].blocks
            ],
            [("global", "limit", True), ("function", "check", True)],
        )
        self.assertEqual(
            {block.symbol for block in inventory.nonvul_blocks}, {"spacer"}
        )

    def test_unchanged_caller_of_changed_helper_is_not_nonvul(self) -> None:
        before = """\
int helper(int value)
{
    return value + 1;
}

int caller(int value)
{
    return helper(value);
}

int unrelated(void)
{
    return 0;
}
"""
        after = before.replace("return value + 1;", "return value + 2;")
        patch = _patch(before, after)

        strict = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="c",
            patch=patch,
        )
        isolated = extract_candidate_inventory_isolated(
            before_source=before,
            after_source=after,
            language="c",
            patch=patch,
        ).inventory

        for inventory in (strict, isolated):
            self.assertEqual(
                {block.symbol for block in inventory.vulnerability_groups[0].blocks},
                {"helper"},
            )
            self.assertEqual(
                {block.symbol for block in inventory.nonvul_blocks},
                {"unrelated"},
            )

    def test_windows_signature_shadow_preserves_original_nana_style_code(self) -> None:
        before = """\
class Archive
{
public:
    HRESULT STDMETHODCALLTYPE Extract(
        _In_opt_ const unsigned* Indices,
        _In_ unsigned NumItems,
        _Out_ int* Result)
    {
        unsigned ActualFileIndex = Indices ? Indices[0] : 0;
        *Result = Indices[0];
        return 0;
    }

    HRESULT STDMETHODCALLTYPE Safe(_Out_ int* Result)
    {
        *Result = 0;
        return 0;
    }
};
"""
        after = before.replace("*Result = Indices[0];", "*Result = ActualFileIndex;")

        inventory = extract_candidate_inventory(
            before_source=before,
            after_source=after,
            language="cpp",
            patch=_patch(before, after, context=3),
        )

        self.assertEqual(
            inventory.parser_compatibility,
            ("STDMETHODCALLTYPE", "_In_opt_", "_Out_", "_In_"),
        )
        self.assertEqual(len(inventory.vulnerability_groups), 1)
        extract_block = next(
            block
            for block in inventory.vulnerability_groups[0].blocks
            if block.symbol and block.symbol.endswith("Extract")
        )
        self.assertIn("HRESULT STDMETHODCALLTYPE Extract", extract_block.before_code)
        self.assertIn("_In_opt_ const unsigned* Indices", extract_block.before_code)
        self.assertIn("*Result = Indices[0];", extract_block.before_code)
        self.assertIn("*Result = ActualFileIndex;", extract_block.after_code)
        safe_block = next(
            block
            for block in inventory.nonvul_blocks
            if block.symbol and block.symbol.endswith("Safe")
        )
        self.assertEqual(safe_block.before_code, safe_block.after_code)
        self.assertIn("STDMETHODCALLTYPE Safe(_Out_", safe_block.before_code)


if __name__ == "__main__":
    unittest.main()
