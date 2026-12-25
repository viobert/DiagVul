from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import sys
from array import array
from collections import Counter
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path
from typing import Any, TextIO

import pyarrow.parquet as pq
from datasketch import MinHash

from diagvul.common.io import (require_new_outputs, save_dataset,
                              validate_sequential_id as _validate_sequential_id)
from diagvul.common.reporting import nested_source_label as _nested_source_label
from diagvul.common.reporting import (
    progress_line,
    upsert_markdown_section,
)
from diagvul.dedup.fingerprint import shingles, type2_consistent_tokens
from diagvul.dedup.steps.hash import load_hash_input
from diagvul.dedup.policy import keep_key, label_name, source_name
from diagvul.dedup.steps.syntax import (TOKENS_FILENAME, load_parse_rows as _load_parse_rows,
                                        eligible_parse_row as _eligible_parse_row)


TYPE3_DB_FILENAME = "type3_lsh.sqlite"
TYPE3_SUMMARY_FILENAME = "type3_summary.json"
TYPE3_PAIRS_FILENAME = "type3_scored_pairs.jsonl"
TYPE3_DROPPED_FILENAME = "type3_same_label_dropped_records.jsonl"


def default_type3_work_dir(dataset_path: Path) -> Path:
    return Path(dataset_path).parent / "dedup" / "type3"


def default_type3_output_path(dataset_path: Path) -> Path:
    return Path(dataset_path).with_name(f"{Path(dataset_path).name}_type3_dedup")


def _progress(stream: TextIO | None, label: str, idx: int, progress_every: int) -> None:
    if stream is not None and progress_every and idx and idx % progress_every == 0:
        print(f"{label}={idx}", file=stream, flush=True)


def _signature_from_shingles(values: set[str], num_perm: int) -> bytes:
    minhash = MinHash(num_perm=num_perm)
    for value in values:
        minhash.update(value.encode("utf-8", errors="surrogatepass"))
    sig = array("Q", (int(value) for value in minhash.hashvalues))
    return sig.tobytes()


def _signature_to_array(blob: bytes) -> array[int]:
    sig = array("Q")
    sig.frombytes(blob)
    return sig


def _signature_similarity(left: bytes, right: bytes) -> float:
    left_sig = _signature_to_array(left)
    right_sig = _signature_to_array(right)
    if len(left_sig) != len(right_sig):
        raise ValueError(f"Signature length mismatch: {len(left_sig)} != {len(right_sig)}")
    if not left_sig:
        return 0.0
    matches = sum(1 for a, b in zip(left_sig, right_sig, strict=True) if a == b)
    return matches / len(left_sig)


def _bucket_keys(signature: bytes, *, num_perm: int, bands: int) -> list[str]:
    if num_perm % bands != 0:
        raise ValueError(f"num_perm must be divisible by bands: {num_perm} % {bands}")
    rows_per_band = num_perm // bands
    keys: list[str] = []
    for band_idx in range(bands):
        start = band_idx * rows_per_band * 8
        end = start + rows_per_band * 8
        chunk = signature[start:end]
        digest = hashlib.blake2b(chunk, digest_size=16).hexdigest()
        keys.append(f"{band_idx}:{digest}")
    return keys


def _tier(approx_jaccard: float, length_ratio: float) -> str:
    if approx_jaccard >= 0.95 and length_ratio >= 0.90:
        return "high_confidence"
    if approx_jaccard >= 0.90 and length_ratio >= 0.80:
        return "review"
    if approx_jaccard >= 0.80:
        return "report_only"
    return "below_threshold"


def _label_pair(left: str, right: str) -> str:
    if left == right:
        return f"{left}-{right}"
    return "vul-nonvul"


def _init_db(path: Path) -> sqlite3.Connection:
    require_new_outputs(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute(
        "CREATE TABLE signatures ("
        "id INTEGER PRIMARY KEY, "
        "source_id TEXT NOT NULL, "
        "source TEXT NOT NULL, "
        "label TEXT NOT NULL, "
        "token_count INTEGER NOT NULL, "
        "signature BLOB NOT NULL)"
    )
    conn.execute("CREATE TABLE buckets (bucket_key TEXT NOT NULL, id INTEGER NOT NULL)")
    return conn


def _build_lsh_database(
    *,
    syntax_dir: Path,
    parse_rows: list[dict[str, Any]],
    db_path: Path,
    shingle_size: int,
    num_perm: int,
    bands: int,
    progress_every: int,
    progress_stream: TextIO | None,
) -> dict[str, Any]:
    tokens_path = Path(syntax_dir) / TOKENS_FILENAME
    if not tokens_path.exists():
        raise FileNotFoundError(tokens_path)

    conn = _init_db(db_path)
    signature_batch: list[tuple[Any, ...]] = []
    bucket_batch: list[tuple[str, int]] = []
    rows_seen = 0
    eligible_rows = 0
    skipped_parse_issue = 0
    skipped_no_shingles = 0
    token_total = 0

    parquet = pq.ParquetFile(tokens_path)
    try:
        for batch in parquet.iter_batches(batch_size=5000):
            for record in batch.to_pylist():
                row_id = int(record["id"])
                if row_id != rows_seen:
                    raise ValueError(f"Unexpected token row id at row {rows_seen}: {row_id}")
                _progress(progress_stream, "type3_lsh_indexed", row_id, progress_every)
                rows_seen += 1
                parse_row = parse_rows[row_id]
                if not _eligible_parse_row(parse_row):
                    skipped_parse_issue += 1
                    continue
                tokens = list(record["tokens"])
                token_types = list(record["token_types"])
                normalized = type2_consistent_tokens(tokens, token_types)
                shingle_values = shingles(normalized, shingle_size)
                if not shingle_values:
                    skipped_no_shingles += 1
                    continue
                signature = _signature_from_shingles(shingle_values, num_perm)
                eligible_rows += 1
                token_total += len(normalized)
                label = label_name(bool(parse_row["label"]))
                signature_batch.append(
                    (
                        row_id,
                        str(parse_row["source_id"]),
                        str(parse_row["source"]),
                        label,
                        len(normalized),
                        signature,
                    )
                )
                for key in _bucket_keys(signature, num_perm=num_perm, bands=bands):
                    bucket_batch.append((key, row_id))
                if len(signature_batch) >= 5000:
                    conn.executemany(
                        "INSERT INTO signatures VALUES (?, ?, ?, ?, ?, ?)", signature_batch
                    )
                    conn.executemany("INSERT INTO buckets VALUES (?, ?)", bucket_batch)
                    signature_batch.clear()
                    bucket_batch.clear()
        if signature_batch:
            conn.executemany("INSERT INTO signatures VALUES (?, ?, ?, ?, ?, ?)", signature_batch)
            conn.executemany("INSERT INTO buckets VALUES (?, ?)", bucket_batch)
        conn.commit()
        conn.execute("CREATE INDEX idx_buckets_key ON buckets(bucket_key)")
        conn.execute("CREATE INDEX idx_buckets_id ON buckets(id)")
        conn.commit()
    except Exception:
        conn.close()
        raise
    finally:
        conn.close()

    if rows_seen != len(parse_rows):
        raise ValueError(f"Token row mismatch: {rows_seen} != {len(parse_rows)}")

    return {
        "rows_seen": rows_seen,
        "eligible_rows": eligible_rows,
        "skipped_parse_issue": skipped_parse_issue,
        "skipped_no_shingles": skipped_no_shingles,
        "avg_tokens": token_total / eligible_rows if eligible_rows else 0,
    }


def _fetch_signature_rows(conn: sqlite3.Connection, ids: list[int]) -> dict[int, dict[str, Any]]:
    placeholders = ",".join("?" for _ in ids)
    rows = conn.execute(
        "SELECT id, source_id, source, label, token_count, signature "
        f"FROM signatures WHERE id IN ({placeholders})",
        ids,
    ).fetchall()
    return {
        int(row[0]): {
            "id": int(row[0]),
            "source_id": str(row[1]),
            "source": str(row[2]),
            "label": str(row[3]),
            "token_count": int(row[4]),
            "signature": bytes(row[5]),
        }
        for row in rows
    }


def _score_lsh_pairs(
    *,
    db_path: Path,
    output_path: Path,
    max_bucket_size: int,
    max_candidate_pairs: int,
    progress_every: int,
    progress_stream: TextIO | None,
) -> dict[str, Any]:
    conn = sqlite3.connect(db_path)
    seen_pairs: set[tuple[int, int]] = set()
    bucket_count = 0
    candidate_pairs = 0
    written_pairs = 0
    oversized_buckets = 0
    oversized_rows = 0
    tier_counts: Counter[str] = Counter()
    tier_label_pairs: Counter[tuple[str, str]] = Counter()
    bucket_size_hist: Counter[str] = Counter()
    cap_reached = False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        total_candidate_buckets, total_pair_slots, max_bucket_size_seen = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(size * (size - 1) / 2), 0), COALESCE(MAX(size), 0) "
            "FROM (SELECT COUNT(*) AS size FROM buckets GROUP BY bucket_key HAVING size > 1)"
        ).fetchone()
        total_oversized_buckets, total_oversized_rows, total_oversized_pair_slots = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(size), 0), COALESCE(SUM(size * (size - 1) / 2), 0) "
            "FROM (SELECT COUNT(*) AS size FROM buckets GROUP BY bucket_key HAVING size > ?)",
            (max_bucket_size,),
        ).fetchone()
        bucket_rows = conn.execute(
            "SELECT bucket_key, COUNT(*) AS size FROM buckets GROUP BY bucket_key HAVING size > 1"
        )
        with output_path.open("w", encoding="utf-8") as handle:
            for bucket_key, size in bucket_rows:
                bucket_count += 1
                _progress(progress_stream, "type3_buckets_scored", bucket_count, progress_every)
                size = int(size)
                hist_key = str(size if size <= 20 else int(math.ceil(size / 50) * 50))
                bucket_size_hist[hist_key] += 1
                if size > max_bucket_size:
                    oversized_buckets += 1
                    oversized_rows += size
                    continue
                ids = [
                    int(row[0])
                    for row in conn.execute(
                        "SELECT id FROM buckets WHERE bucket_key = ? ORDER BY id", (bucket_key,)
                    )
                ]
                row_by_id = _fetch_signature_rows(conn, ids)
                for id_a, id_b in combinations(ids, 2):
                    pair = (id_a, id_b)
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)
                    candidate_pairs += 1
                    if candidate_pairs > max_candidate_pairs:
                        cap_reached = True
                        break
                    left = row_by_id[id_a]
                    right = row_by_id[id_b]
                    approx_jaccard = _signature_similarity(left["signature"], right["signature"])
                    length_ratio = (
                        min(left["token_count"], right["token_count"])
                        / max(left["token_count"], right["token_count"])
                        if max(left["token_count"], right["token_count"])
                        else 0.0
                    )
                    tier = _tier(approx_jaccard, length_ratio)
                    tier_counts[tier] += 1
                    tier_label_pairs[(tier, _label_pair(left["label"], right["label"]))] += 1
                    if tier == "below_threshold":
                        continue
                    handle.write(
                        json.dumps(
                            {
                                "id_a": id_a,
                                "source_id_a": left["source_id"],
                                "source_a": left["source"],
                                "label_a": left["label"],
                                "id_b": id_b,
                                "source_id_b": right["source_id"],
                                "source_b": right["source"],
                                "label_b": right["label"],
                                "approx_minhash_jaccard": approx_jaccard,
                                "length_ratio": length_ratio,
                                "tier": tier,
                                "bucket_key": str(bucket_key),
                            },
                            ensure_ascii=False,
                        )
                    )
                    handle.write("\n")
                    written_pairs += 1
                if cap_reached:
                    break
    finally:
        conn.close()

    return {
        "candidate_buckets": bucket_count,
        "candidate_buckets_scanned": bucket_count,
        "candidate_buckets_total": int(total_candidate_buckets),
        "candidate_pair_slots_total": int(total_pair_slots),
        "candidate_pairs_scored": candidate_pairs,
        "candidate_pair_cap": max_candidate_pairs,
        "candidate_pair_cap_reached": cap_reached,
        "written_pairs": written_pairs,
        "oversized_buckets": oversized_buckets,
        "oversized_rows": oversized_rows,
        "oversized_buckets_total": int(total_oversized_buckets),
        "oversized_rows_total": int(total_oversized_rows),
        "oversized_pair_slots_total": int(total_oversized_pair_slots),
        "max_bucket_size_seen": int(max_bucket_size_seen),
        "tier_counts": dict(sorted(tier_counts.items())),
        "tier_label_pair_counts": {
            f"{tier}|{label_pair}": count
            for (tier, label_pair), count in sorted(tier_label_pairs.items())
        },
        "bucket_size_histogram": dict(
            sorted(bucket_size_hist.items(), key=lambda item: int(item[0]))
        ),
    }


def write_type3_report(path: Path, summary: dict[str, Any]) -> None:
    scoring = summary["scoring"]
    candidate_buckets_total = scoring.get("candidate_buckets_total", scoring["candidate_buckets"])
    candidate_buckets_scanned = scoring.get("candidate_buckets_scanned", scoring["candidate_buckets"])
    oversized_buckets_total = scoring.get("oversized_buckets_total", scoring["oversized_buckets"])
    written_label_counts = summary.get("written_tier_label_pair_counts", {})

    tier_lines = [
        progress_line(tier, count, scoring["candidate_pairs_scored"])
        for tier, count in sorted(summary["scoring"]["tier_counts"].items())
    ]
    written_label_lines: list[str] = []
    if written_label_counts:
        total_written_label = sum(int(count) for count in written_label_counts.values())
        for key, count in sorted(written_label_counts.items()):
            written_label_lines.append(
                progress_line(key.replace("|", " "), int(count), total_written_label)
            )

    lines = [
        "## Type-3 近重复候选",
        "",
        f"- Dataset: `{summary['dataset']}`",
        f"- Syntax dir: `{summary['syntax_dir']}`",
        f"- LSH database: `{summary['lsh_database']}`",
        f"- Scored pair output: `{summary['scored_pairs']}`",
        f"- Eligible rows: {summary['lsh_build']['eligible_rows']:,}",
        f"- Candidate buckets total: {candidate_buckets_total:,}",
        f"- Candidate buckets scanned: {candidate_buckets_scanned:,}",
        f"- Candidate pairs scored: {scoring['candidate_pairs_scored']:,}",
        f"- Candidate pair cap reached: {str(scoring['candidate_pair_cap_reached']).lower()}",
        f"- Written report pairs: {scoring['written_pairs']:,}",
        f"- Oversized buckets total: {oversized_buckets_total:,}",
        f"- Oversized buckets skipped while scoring: {scoring['oversized_buckets']:,}",
    ]
    if "candidate_pair_slots_total" in scoring:
        lines.append(f"- Raw bucket pair slots total: {scoring['candidate_pair_slots_total']:,}")
    if "max_bucket_size_seen" in scoring:
        lines.append(f"- Max bucket size seen: {scoring['max_bucket_size_seen']:,}")
    lines.extend(
        [
            "",
            "### Tiers",
            "",
            "```text",
            *tier_lines,
            "```",
        ]
    )
    if written_label_lines:
        lines.extend(
            [
                "",
                "### Written Pair Labels",
                "",
                "```text",
                *written_label_lines,
                "```",
            ]
        )
    lines.extend(
        [
            "",
            "### Bucket Policy",
            "",
            (
                f"Buckets larger than `{summary['parameters']['max_bucket_size']}` rows are "
                "counted as oversized and are not expanded into pair combinations."
            ),
            "",
            "Type-3 analyze 只写出近重复候选；是否删除由后续 Type-3 apply 策略决定。",
        ]
    )
    upsert_markdown_section(
        path,
        "dedup.type3",
        "\n".join(lines),
        title="# DiagVul 去重报告",
    )


def analyze_type3_candidates(
    *,
    dataset_path: Path,
    syntax_dir: Path,
    work_dir: Path | None = None,
    report_path: Path | None = None,
    shingle_size: int = 5,
    num_perm: int = 128,
    bands: int = 32,
    max_bucket_size: int = 500,
    max_candidate_pairs: int = 1_000_000,
    progress_every: int = 100_000,
    progress_stream: TextIO | None = sys.stderr,
) -> dict[str, Any]:
    dataset_path = Path(dataset_path)
    syntax_dir = Path(syntax_dir)
    work_dir = Path(work_dir) if work_dir else default_type3_work_dir(dataset_path)
    report_path = Path(report_path) if report_path else Path("docs/mainline/dedup/dedup_report.md")
    db_path = work_dir / TYPE3_DB_FILENAME
    summary_path = work_dir / TYPE3_SUMMARY_FILENAME
    scored_pairs_path = work_dir / TYPE3_PAIRS_FILENAME

    if shingle_size <= 0:
        raise ValueError(f"shingle_size must be positive: {shingle_size}")
    if num_perm <= 0:
        raise ValueError(f"num_perm must be positive: {num_perm}")
    if bands <= 0 or num_perm % bands != 0:
        raise ValueError(f"bands must be positive and divide num_perm: {bands}, {num_perm}")
    if max_bucket_size < 2:
        raise ValueError(f"max_bucket_size must be at least 2: {max_bucket_size}")
    if max_candidate_pairs <= 0:
        raise ValueError(f"max_candidate_pairs must be positive: {max_candidate_pairs}")

    dataset = load_hash_input(dataset_path)
    parse_rows = _load_parse_rows(syntax_dir, dataset)
    lsh_build = _build_lsh_database(
        syntax_dir=syntax_dir,
        parse_rows=parse_rows,
        db_path=db_path,
        shingle_size=shingle_size,
        num_perm=num_perm,
        bands=bands,
        progress_every=progress_every,
        progress_stream=progress_stream,
    )
    scoring = _score_lsh_pairs(
        db_path=db_path,
        output_path=scored_pairs_path,
        max_bucket_size=max_bucket_size,
        max_candidate_pairs=max_candidate_pairs,
        progress_every=progress_every,
        progress_stream=progress_stream,
    )
    summary = {
        "dataset": str(dataset_path),
        "syntax_dir": str(syntax_dir),
        "work_dir": str(work_dir),
        "summary": str(summary_path),
        "report": str(report_path),
        "lsh_database": str(db_path),
        "scored_pairs": str(scored_pairs_path),
        "parameters": {
            "shingle_size": shingle_size,
            "num_perm": num_perm,
            "bands": bands,
            "max_bucket_size": max_bucket_size,
            "max_candidate_pairs": max_candidate_pairs,
        },
        "lsh_build": lsh_build,
        "scoring": scoring,
        "apply_policy": "report_only",
    }
    work_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_type3_report(report_path, summary)
    return summary


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            self.parent[root_left] = root_right
        elif self.rank[root_left] > self.rank[root_right]:
            self.parent[root_right] = root_left
        else:
            self.parent[root_right] = root_left
            self.rank[root_left] += 1


def _write_type3_apply_report(path: Path, summary: dict[str, Any]) -> None:
    total_dropped = int(summary["duplicate_rows_to_drop"])
    label_lines = [
        progress_line(label, count, total_dropped)
        for label, count in sorted(summary["dropped_by_label"].items())
    ]
    source_lines = [
        progress_line(source, count, total_dropped)
        for source, count in sorted(
            summary["dropped_by_source"].items(),
            key=lambda item: item[1],
            reverse=True,
        )[:5]
    ]
    pair_total = int(summary["qualifying_pairs"])
    pair_lines = [
        progress_line(label, count, pair_total)
        for label, count in sorted(summary["qualifying_pairs_by_label"].items())
    ]
    lines = [
        "## Type-3 同类近似去重",
        "",
        f"- Dataset: `{summary['dataset']}`",
        f"- Scored pairs: `{summary['scored_pairs']}`",
        f"- Output: `{summary['output']}`",
        f"- Dropped records: `{summary['dropped_records']}`",
        f"- Input rows: {summary['input_rows']:,}",
        f"- Output rows: {summary['output_rows']:,}",
        f"- Duplicate components: {summary['duplicate_components']:,}",
        "",
        "### 策略",
        "",
        (
            "`vul-vul` 使用 MinHash 近似 Jaccard "
            f"`>= {summary['thresholds']['vul']}`；`non-vul/non-vul` 使用 "
            f"`>= {summary['thresholds']['nonvul']}`。两类都需要 "
            f"`length_ratio >= {summary['min_length_ratio']}` 才会自动删除。"
        ),
        "",
        "跨 label 近似 pair 不参与删除。",
        "",
        "### Qualifying Pairs",
        "",
        "```text",
        *pair_lines,
        "```",
        "",
        "### Label Impact",
        "",
        "```text",
        *label_lines,
        "```",
        "",
        "### Source Impact",
        "",
        "```text",
        *source_lines,
        "```",
    ]
    upsert_markdown_section(
        path,
        "dedup.type3_apply",
        "\n".join(lines),
        title="# DiagVul 去重报告",
    )


def apply_type3_same_label_dedup(
    *,
    dataset_path: Path,
    scored_pairs_path: Path,
    output_path: Path | None = None,
    work_dir: Path | None = None,
    summary_path: Path | None = None,
    report_path: Path | None = None,
    vul_threshold: float = 0.95,
    nonvul_threshold: float = 0.88,
    min_length_ratio: float = 0.90,
    dry_run: bool = False,
    progress_every: int = 100_000,
    progress_stream: TextIO | None = sys.stderr,
) -> dict[str, Any]:
    dataset_path = Path(dataset_path)
    scored_pairs_path = Path(scored_pairs_path)
    output_path = Path(output_path) if output_path else default_type3_output_path(dataset_path)
    work_dir = Path(work_dir) if work_dir else default_type3_work_dir(dataset_path)
    summary_path = (
        Path(summary_path)
        if summary_path
        else output_path.parent / f"{output_path.name}_summary.json"
    )
    report_path = Path(report_path) if report_path else Path("docs/mainline/dedup/dedup_report.md")
    dropped_path = work_dir / TYPE3_DROPPED_FILENAME

    if not scored_pairs_path.exists():
        raise FileNotFoundError(scored_pairs_path)
    if dataset_path.resolve() == output_path.resolve():
        raise ValueError("Type-3 dedup output path must differ from input dataset path.")
    if not dry_run:
        require_new_outputs(output_path, summary_path, dropped_path,
                            work_dir / "type3_same_label_apply_summary.json",
                            input_paths=(dataset_path, scored_pairs_path))
    if not 0 < vul_threshold <= 1:
        raise ValueError(f"vul_threshold must be in (0, 1]: {vul_threshold}")
    if not 0 < nonvul_threshold <= 1:
        raise ValueError(f"nonvul_threshold must be in (0, 1]: {nonvul_threshold}")
    if not 0 < min_length_ratio <= 1:
        raise ValueError(f"min_length_ratio must be in (0, 1]: {min_length_ratio}")

    dataset = load_hash_input(dataset_path)
    meta: list[dict[str, Any]] = []
    for idx, raw_row in enumerate(dataset):
        _progress(progress_stream, "type3_apply_meta_loaded", idx, progress_every)
        row = dict(raw_row)
        _validate_sequential_id(row, idx)
        source_id = str(row["source_id"])
        meta.append(
            {
                "source_id": source_id,
                "source": source_name(source_id),
                "label": label_name(row["label"]),
                "keep_key": keep_key(row),
            }
        )

    union_find = _UnionFind(dataset.num_rows)
    touched_ids: set[int] = set()
    qualifying_pairs = 0
    qualifying_pairs_by_label: Counter[str] = Counter()
    filtered_by_threshold: Counter[str] = Counter()
    filtered_by_length_ratio: Counter[str] = Counter()
    skipped_cross_label_pairs = 0
    skipped_invalid_pairs = 0
    total_pairs_read = 0

    with scored_pairs_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            total_pairs_read += 1
            _progress(progress_stream, "type3_apply_pairs_read", total_pairs_read, progress_every)
            record = json.loads(line)
            id_a = int(record["id_a"])
            id_b = int(record["id_b"])
            if not (0 <= id_a < dataset.num_rows and 0 <= id_b < dataset.num_rows):
                raise ValueError(f"Pair id out of range at {scored_pairs_path}:{line_no}")
            label_a = str(record["label_a"])
            label_b = str(record["label_b"])
            if label_a != meta[id_a]["label"] or label_b != meta[id_b]["label"]:
                raise ValueError(
                    f"Pair label mismatch at {scored_pairs_path}:{line_no}: "
                    f"pair={label_a}/{label_b}, dataset={meta[id_a]['label']}/{meta[id_b]['label']}"
                )
            if label_a != label_b:
                skipped_cross_label_pairs += 1
                continue
            if label_a not in {"vul", "nonvul"}:
                skipped_invalid_pairs += 1
                continue
            threshold = vul_threshold if label_a == "vul" else nonvul_threshold
            approx = float(record["approx_minhash_jaccard"])
            length_ratio = float(record["length_ratio"])
            if approx < threshold:
                filtered_by_threshold[label_a] += 1
                continue
            if length_ratio < min_length_ratio:
                filtered_by_length_ratio[label_a] += 1
                continue
            union_find.union(id_a, id_b)
            touched_ids.add(id_a)
            touched_ids.add(id_b)
            qualifying_pairs += 1
            qualifying_pairs_by_label[label_a] += 1

    components: dict[int, list[int]] = {}
    for row_id in touched_ids:
        components.setdefault(union_find.find(row_id), []).append(row_id)

    duplicate_components: list[dict[str, Any]] = []
    drop_ids: set[int] = set()
    drop_records: dict[int, dict[str, Any]] = {}
    dropped_by_source: Counter[str] = Counter()
    dropped_by_label: Counter[str] = Counter()
    dropped_by_source_label: Counter[tuple[str, str]] = Counter()

    for component_idx, member_ids in enumerate(
        sorted(components.values(), key=lambda values: (-len(values), min(values))),
        start=1,
    ):
        if len(member_ids) <= 1:
            continue
        labels = {meta[row_id]["label"] for row_id in member_ids}
        if len(labels) != 1:
            raise ValueError(f"Type-3 same-label component unexpectedly mixed labels: {labels}")
        keep_id = min(member_ids, key=lambda row_id: meta[row_id]["keep_key"])
        component_label = meta[keep_id]["label"]
        duplicate_components.append(
            {
                "component_id": component_idx,
                "label": component_label,
                "size": len(member_ids),
                "keep_id": keep_id,
            }
        )
        for row_id in member_ids:
            if row_id == keep_id:
                continue
            drop_ids.add(row_id)
            source = meta[row_id]["source"]
            label = meta[row_id]["label"]
            dropped_by_source[source] += 1
            dropped_by_label[label] += 1
            dropped_by_source_label[(source, label)] += 1
            drop_records[row_id] = {
                "id": row_id,
                "source_id": meta[row_id]["source_id"],
                "source": source,
                "label": label,
                "reason": "type3_same_label_duplicate",
                "component_id": component_idx,
                "component_label": component_label,
                "component_size": len(member_ids),
                "kept_id": keep_id,
                "kept_source_id": meta[keep_id]["source_id"],
                "kept_source": meta[keep_id]["source"],
                "kept_label": meta[keep_id]["label"],
            }

    summary = {
        "dataset": str(dataset_path),
        "scored_pairs": str(scored_pairs_path),
        "output": str(output_path),
        "output_summary": str(summary_path),
        "work_dir": str(work_dir),
        "dropped_records": str(dropped_path),
        "report": str(report_path),
        "dry_run": dry_run,
        "input_rows": dataset.num_rows,
        "output_rows": dataset.num_rows - len(drop_ids),
        "duplicate_components": len(duplicate_components),
        "duplicate_rows_to_drop": len(drop_ids),
        "total_pairs_read": total_pairs_read,
        "qualifying_pairs": qualifying_pairs,
        "qualifying_pairs_by_label": dict(sorted(qualifying_pairs_by_label.items())),
        "filtered_by_threshold": dict(sorted(filtered_by_threshold.items())),
        "filtered_by_length_ratio": dict(sorted(filtered_by_length_ratio.items())),
        "skipped_cross_label_pairs": skipped_cross_label_pairs,
        "skipped_invalid_pairs": skipped_invalid_pairs,
        "dropped_by_source": dict(sorted(dropped_by_source.items())),
        "dropped_by_label": dict(sorted(dropped_by_label.items())),
        "dropped_by_source_label": _nested_source_label(dropped_by_source_label),
        "thresholds": {
            "vul": vul_threshold,
            "nonvul": nonvul_threshold,
        },
        "min_length_ratio": min_length_ratio,
        "policy": "type3_same_label_connected_components",
        "top_components": sorted(
            duplicate_components,
            key=lambda item: item["size"],
            reverse=True,
        )[:20],
    }

    if dry_run:
        return summary

    work_dir.mkdir(parents=True, exist_ok=True)

    def kept_records() -> Iterable[dict[str, Any]]:
        with dropped_path.open("w", encoding="utf-8") as handle:
            for idx, raw_row in enumerate(dataset):
                _progress(progress_stream, "type3_apply_written", idx, progress_every)
                if idx not in drop_ids:
                    yield dict(raw_row)
                    continue
                handle.write(json.dumps(drop_records[idx], ensure_ascii=False))
                handle.write("\n")

    saved_rows = save_dataset(kept_records(), output_path, summary_path=summary_path).num_rows
    if saved_rows != summary["output_rows"]:
        raise ValueError(f"Saved rows mismatch: {saved_rows} != {summary['output_rows']}")
    summary["dry_run"] = False
    apply_summary_path = work_dir / "type3_same_label_apply_summary.json"
    apply_summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_type3_apply_report(report_path, summary)
    return summary


def score_type3_candidates(
    *,
    work_dir: Path,
    report_path: Path | None = None,
    max_bucket_size: int = 500,
    max_candidate_pairs: int = 1_000_000,
    progress_every: int = 100_000,
    progress_stream: TextIO | None = sys.stderr,
) -> dict[str, Any]:
    work_dir = Path(work_dir)
    summary_path = work_dir / TYPE3_SUMMARY_FILENAME
    db_path = work_dir / TYPE3_DB_FILENAME
    scored_pairs_path = work_dir / TYPE3_PAIRS_FILENAME

    if not summary_path.exists():
        raise FileNotFoundError(summary_path)
    if not db_path.exists():
        raise FileNotFoundError(db_path)
    if max_bucket_size < 2:
        raise ValueError(f"max_bucket_size must be at least 2: {max_bucket_size}")
    if max_candidate_pairs <= 0:
        raise ValueError(f"max_candidate_pairs must be positive: {max_candidate_pairs}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    report_path = Path(report_path) if report_path else Path("docs/mainline/dedup/dedup_report.md")
    scoring = _score_lsh_pairs(
        db_path=db_path,
        output_path=scored_pairs_path,
        max_bucket_size=max_bucket_size,
        max_candidate_pairs=max_candidate_pairs,
        progress_every=progress_every,
        progress_stream=progress_stream,
    )
    summary["parameters"]["max_bucket_size"] = max_bucket_size
    summary["parameters"]["max_candidate_pairs"] = max_candidate_pairs
    summary["scoring"] = scoring
    summary["report"] = str(report_path)
    summary["scored_pairs"] = str(scored_pairs_path)
    summary["apply_policy"] = "report_only"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_type3_report(report_path, summary)
    return summary
