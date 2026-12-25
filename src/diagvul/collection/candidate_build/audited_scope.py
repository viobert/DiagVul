"""Narrow, human-audited scopes for irreducible commit/CVE ambiguity.

These rules are not vulnerability labels.  They only prevent one CVE reference
from being copied onto a different repair contained in the same commit.  A
rule is either positive-only (an unlisted path/symbol group is excluded) or an
explicit no-repair decision (the allowed group list is empty).  Changing
extraction output requires a new explicit audit rule.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping


AUDITED_SCOPE_POLICY = "human_audited_scope_v3"

_ESP_WPS_FIX_COMMITS = (
    "60f992a26de17bb5406f2149a2f8282dd7ad1c59",
    "6f6766f917bc940ffbcc97eac4765a6ab15d5f79",
    "73a587d42a57ece1962b6a4c530b574600650f63",
    "b209fae993d795255827ce6b2b0d6942a377f5d4",
    "b88befde6b5addcdd8d7373ce55c8052dea1e855",
    "cad36beb4cde27abcf316cd90d8d8dddbc6f213a",
    "de28801e8ea6a736b6f0db6fc0c682739363bb41",
)

_ESP_PROTOCOMM_FIX_COMMITS = (
    ("0540c85140c2c06c0cbecc8843277ea676d5c4a9", False),
    ("1ff264abf2504cade46f0ce3a03f821310bcf6d7", False),
    ("47552ff4fd824caf38215468ebd2f31fb5f36d70", False),
    ("4c3fdcd316f780bab4ae5aa73c9626ea9fe24ac6", True),
    ("894c28afe3f2f8f31ff25b64191883517dddb5cf", False),
    ("cde7b7362adc15638c141c249681cbe5d23de663", True),
    ("dba9a7dc01e4dab14c77d328f6a6f46369aeee63", True),
)

_ESP_PROTOCOMM_BLE_SYMBOLS = (
    "protocomm_ble_transport_active",
    "protocomm_ble_reset_prepare_write",
    "handle_to_handler",
    "transport_simple_ble_read",
    "prepare_write_event_env",
    "transport_simple_ble_write",
    "transport_simple_ble_exec_write",
    "transport_simple_ble_disconnect",
    "transport_simple_ble_connect",
    "transport_simple_ble_set_mtu",
    "protocomm_ble_cleanup",
    "protocomm_ble_stop",
)

_ESP_PROTOCOMM_NIMBLE_SYMBOLS = (
    "protocomm_ble_transport_active",
    "uuid128_to_handler",
    "gatt_svr_dsc_access",
    "gatt_svr_chr_access",
    "transport_simple_ble_disconnect",
    "transport_simple_ble_connect",
    "transport_simple_ble_set_mtu",
)

_KERNEL_KUNIT_ONLY_FIXES = (
    (
        "CVE-2025-71296",
        "3f41307d589c2f25d556d47b165df808124cd0c4",
    ),
    (
        "CVE-2025-71296",
        "8baeee2c1c0cdb3a8eac3b8f38156cce6ee1a69f",
    ),
    (
        "CVE-2025-71296",
        "cdf8bbbd9017adcfb91ad9a902198d4b507719a9",
    ),
    (
        "CVE-2025-71298",
        "07cfcab370da06f26c273306571cbb0bfa3b9c52",
    ),
    (
        "CVE-2025-71298",
        "607d07d8cc0b835a8701259f08a03dc149b79b4f",
    ),
    (
        "CVE-2025-71298",
        "9cc77691b5fd615625955cedf726da57543088f1",
    ),
    (
        "CVE-2025-71301",
        "6b953d92f2f29e74b125617c6f00300fa1bed97e",
    ),
    (
        "CVE-2025-71301",
        "cda83b099f117f2a28a77bf467af934cb39e49cf",
    ),
    (
        "CVE-2025-71301",
        "e7b7022f11d3cf281c726117478696b83681bf11",
    ),
)

# Stable identities intentionally avoid source_id, logical_task_id, line number,
# and block_id because those are derived by the candidate producer.  The scope
# is instead bound to the immutable CVE/repository/fix commit plus exact source
# path and patch-seeded source symbol.
_RULES: tuple[dict[str, Any], ...] = (
    {
        "rule_id": "libusb_cve_2026_23679_version_only_nonrepair_v1",
        "cve_id": "CVE-2026-23679",
        "repository": "https://github.com/libusb/libusb.git",
        "fix_commit": "578ab76b4c434f8b204137ab6d7310689c7a9704",
        "allowed_groups": (),
        "rationale": (
            "The referenced commit only advances the libusb version nano "
            "macro; it contains no code repair for this CVE."
        ),
        "evidence": (
            "The only extracted C/C++ change is LIBUSB_NANO in "
            "libusb/version_nano.h.  Version metadata is neither the "
            "vulnerable implementation nor its repair."
        ),
    },
    {
        "rule_id": "opensc_cve_2025_66038_atr_metadata_nonrepair_v1",
        "cve_id": "CVE-2025-66038",
        "repository": "https://github.com/OpenSC/OpenSC.git",
        "fix_commit": "6db171bcb6fd7cb3b51098fefbb3b28e44f0a79c",
        "allowed_groups": (),
        "rationale": (
            "The referenced change only edits an IDPrime ATR declaration and "
            "does not repair the code path described by this CVE."
        ),
        "evidence": (
            "The sole extracted group is the idprime_atrs declaration in "
            "src/libopensc/card-idprime.c; no executable vulnerability repair "
            "is present in this commit."
        ),
    },
    {
        "rule_id": "golioth_cve_2026_23747_nonrepair_reorganization_v1",
        "cve_id": "CVE-2026-23747",
        "repository": "https://github.com/golioth/golioth-firmware-sdk.git",
        "fix_commit": "48f521bcc0187ada2b9cbdad31dc380e6c7b7332",
        "allowed_groups": (),
        "rationale": (
            "The referenced commit reorganizes Payload Utils but does not "
            "repair the network-length stack overflow described by this CVE. "
            "No changed group in the commit is a valid vulnerability pair."
        ),
        "evidence": (
            "The vulnerable golioth_payload_as_int and "
            "golioth_payload_as_float implementations are moved verbatim from "
            "deleted src/golioth_lightdb.c into added "
            "src/golioth_payload_utils.c; the only pairable C change is an "
            "unrelated remote-shell include rename."
        ),
    },
    {
        "rule_id": "nanonng_cve_2026_25627_log_move_nonrepair_v1",
        "cve_id": "CVE-2026-25627",
        "repository": "https://github.com/nanomq/NanoNNG.git",
        "fix_commit": "e80b30bad6d855593a68d18f2785bfaca6faf09e",
        "allowed_groups": (),
        "rationale": (
            "The referenced commit only moves a broker TLS log relative to "
            "object cleanup and does not repair the MQTT-over-WebSocket "
            "Remaining Length out-of-bounds vulnerability."
        ),
        "evidence": (
            "The broker_tls.c change moves NNI_FREE_STRUCT after a log in "
            "tlstran_pipe_fini.  It does not parse or validate MQTT Remaining "
            "Length and therefore provides no valid vulnerability pair."
        ),
    },
    *(
        {
            "rule_id": (
                f"kernel_{cve_id.lower().replace('-', '_')}_kunit_only_"
                f"{fix_commit[:12]}_v1"
            ),
            "cve_id": cve_id,
            "repository": (
                "https://git.kernel.org/pub/scm/linux/kernel/git/stable/"
                "linux.git"
            ),
            "fix_commit": fix_commit,
            "allowed_groups": (),
            "rationale": (
                "This stable backport changes only an embedded KUnit test "
                "interface and is not a production vulnerability repair."
            ),
            "evidence": (
                "The changed preprocessor block is under "
                "CONFIG_DRM_GEM_SHMEM_HELPER_TEST in "
                "drivers/gpu/drm/drm_gem_shmem_helper.c.  The upstream text "
                "states that the export is only for KUnit tests and is not an "
                "interface for regular drivers."
            ),
        }
        for cve_id, fix_commit in _KERNEL_KUNIT_ONLY_FIXES
    ),
    *(
        {
            "rule_id": (
                "esp_idf_cve_2026_25532_wps_"
                f"{fix_commit[:12]}_v1"
            ),
            "cve_id": "CVE-2026-25532",
            "repository": "https://github.com/espressif/esp-idf.git",
            "fix_commit": fix_commit,
            "allowed_groups": (
                {
                    "path": (
                        "components/wpa_supplicant/esp_supplicant/src/"
                        "esp_wps.c"
                    ),
                    "patch_seeded_symbols": (
                        "wps_enrollee_process_msg_frag",
                        "wps_process_wps_mX_req",
                    ),
                },
            ),
            "rationale": (
                "The referenced multi-fix commit contains several independent "
                "supplicant memory-safety repairs.  This CVE is only the "
                "EAP-WSC truncated-payload fragment-length underflow."
            ),
            "evidence": (
                "Across every affected ESP-IDF release commit, the repair is "
                "the exact esp_wps.c group that adds length validation in "
                "wps_enrollee_process_msg_frag and wps_process_wps_mX_req.  "
                "DPP, SAE, hostap, association and roaming changes repair other "
                "defects in the same commit."
            ),
        }
        for fix_commit in _ESP_WPS_FIX_COMMITS
    ),
    *(
        {
            "rule_id": (
                f"esp_idf_{cve_id.lower().replace('-', '_')}_protocomm_"
                f"{fix_commit[:12]}_v1"
            ),
            "cve_id": cve_id,
            "repository": "https://github.com/espressif/esp-idf.git",
            "fix_commit": fix_commit,
            "allowed_groups": (
                {
                    "path": "components/protocomm/src/transports/protocomm_ble.c",
                    "patch_seeded_symbols": (
                        _ESP_PROTOCOMM_BLE_SYMBOLS
                        + (("protocomm_ble_start",) if includes_start else ())
                    ),
                },
                *(
                    (
                        {
                            "path": (
                                "components/protocomm/src/transports/"
                                "protocomm_nimble.c"
                            ),
                            "patch_seeded_symbols": (
                                _ESP_PROTOCOMM_NIMBLE_SYMBOLS
                            ),
                        },
                        {
                            "path": (
                                "components/protocomm/src/transports/"
                                "protocomm_nimble.c"
                            ),
                            "patch_seeded_symbols": ("protocomm_ble_stop",),
                        },
                    )
                    if cve_id == "CVE-2026-25507"
                    else ()
                ),
            ),
            "rationale": (
                (
                    "This CVE is the keep_ble_on callback use-after-free "
                    "repair in a shared ESP-IDF protocomm security commit."
                )
                if cve_id == "CVE-2026-25507"
                else (
                    "This CVE is the cumulative prepare-write length "
                    "out-of-bounds repair in a shared ESP-IDF protocomm "
                    "security commit."
                )
            ),
            "evidence": (
                (
                    "The retained BLE and NimBLE groups contain the active "
                    "callback/lifetime repair.  Header/configuration "
                    "scaffolding is not independently vulnerable."
                )
                if cve_id == "CVE-2026-25507"
                else (
                    "Only protocomm_ble.c changes prepare_write offset/length "
                    "accounting and buffer reset.  The NimBLE active-callback "
                    "guards and stop-only group repair CVE-2026-25507 instead, "
                    "and header/configuration scaffolding is not independently "
                    "vulnerable."
                )
            ),
        }
        for cve_id in ("CVE-2026-25507", "CVE-2026-25508")
        for fix_commit, includes_start in _ESP_PROTOCOMM_FIX_COMMITS
    ),
    {
        "rule_id": "libjwt_cve_2026_33996_jwk_null_parse_v1",
        "cve_id": "CVE-2026-33996",
        "repository": "https://github.com/benmcollins/libjwt.git",
        "fix_commit": "cfd890286fa49ae61b534c937c9f0428b5c6034c",
        "allowed_groups": (
            {
                "path": "libjwt/openssl/jwk-parse.c",
                "patch_seeded_symbols": ("set_one_octet",),
            },
        ),
        "rationale": (
            "The advisory is specifically the RSA-PSS JWK JSON-string NULL "
            "parse; the same omnibus commit contains several unrelated security "
            "repairs."
        ),
        "evidence": (
            "CVE description and immutable commit patch: set_one_octet adds "
            "JSON string/type and NULL checks before octet parsing."
        ),
    },
    {
        "rule_id": "open_iscsi_cve_2026_44943_iqn_path_scope_v1",
        "cve_id": "CVE-2026-44943",
        "repository": "https://github.com/open-iscsi/open-iscsi.git",
        "fix_commit": "668ca1df9c9a1e9bdd5c999ae1d67c9c8909237e",
        "allowed_groups": (
            {
                "path": "usr/discovery.c",
                "patch_seeded_symbols": ("add_target_record",),
            },
            {
                "path": "usr/discovery.c",
                "patch_seeded_symbols": ("discovery_isns_query",),
            },
            {
                "path": "usr/discovery.c",
                "patch_seeded_symbols": ("discovery_isns_reg_node",),
            },
        ),
        "rationale": (
            "This CVE is the IQN validation/path-traversal repair in the second "
            "security section of a two-CVE commit."
        ),
        "evidence": (
            "The commit section carrying Reference: CVE-2026-44943 describes "
            "invalid IQN names; each allowed call site adds iqn_name_valid."
        ),
    },
    {
        "rule_id": "open_iscsi_cve_2026_44944_control_socket_scope_v1",
        "cve_id": "CVE-2026-44944",
        "repository": "https://github.com/open-iscsi/open-iscsi.git",
        "fix_commit": "668ca1df9c9a1e9bdd5c999ae1d67c9c8909237e",
        "allowed_groups": (
            {
                "path": "iscsiuio/src/unix/iscsid_ipc.c",
                "patch_seeded_symbols": ("iscsid_loop",),
            },
        ),
        "rationale": (
            "This CVE is the local iscsiuio control-socket authorization repair "
            "in the first security section of a two-CVE commit."
        ),
        "evidence": (
            "The commit section carrying Reference: CVE-2026-44944 changes "
            "iscsid_loop to validate the accepted peer socket and reject rather "
            "than terminate after an unauthorized connection."
        ),
    },
    {
        "rule_id": "yaml_syck_cve_2026_13713_anchor_node_scope_v1",
        "cve_id": "CVE-2026-13713",
        "repository": "https://github.com/toddr/YAML-Syck.git",
        "fix_commit": "44c90a109ec3215ee7ce747bd11209835e123d8b",
        "allowed_groups": (
            {
                "path": "handler.c",
                "patch_seeded_symbols": (
                    "syck_hdlr_add_anchor",
                    "syck_retire_node",
                    "syck_hdlr_remove_anchor",
                ),
            },
        ),
        "rationale": (
            "The same commit fixes four CVEs.  This CVE is specifically the "
            "anchor-node use-after-free in the add/remove handlers.  The one "
            "retained group contains both vulnerable handlers and the new "
            "retirement helper, so it is the smallest code-only unit with the "
            "cause and repair together."
        ),
        "evidence": (
            "The commit's CVE-2026-13713 section names handler.c, syck_.c and "
            "syck.h.  The syck_.c lifecycle and syck.h field groups are support "
            "scaffolding but are not independently vulnerable code units; "
            "handler.c contains the actual inline free replaced by retirement. "
            "emitter.c/base64 and token.c/newline belong to other CVEs."
        ),
    },
    {
        "rule_id": "freerdp_cve_2026_25952_minmax_scope_v1",
        "cve_id": "CVE-2026-25952",
        "repository": "https://github.com/FreeRDP/FreeRDP.git",
        "fix_commit": "1994e9844212a6dfe0ff12309fef520e888986b5",
        "allowed_groups": (
            {
                "path": "client/X11/xf_rail.c",
                "patch_seeded_symbols": (
                    "xf_rail_send_activate",
                    "xf_rail_paint_surface",
                    "xf_rail_window_icon",
                    "xf_rail_window_cached_icon",
                    "xf_rail_server_local_move_size",
                    "xf_rail_server_min_max_info",
                    "xf_rail_get_window",
                    "xf_rail_return_window",
                ),
            },
        ),
        "rationale": (
            "The shared FreeRDP commit repairs several X11 RAIL lifetime "
            "bugs.  This CVE is the min/max-info path only."
        ),
        "evidence": (
            "The advisory names xf_SetWindowMinMaxInfo, reached through "
            "xf_rail_server_min_max_info.  Extraction joins that entry point "
            "to the exact xf_rail.c lifetime-helper group; xf_window.c and "
            "the other changed files repair different CVEs."
        ),
    },
    {
        "rule_id": "freerdp_cve_2026_25953_surface_update_scope_v1",
        "cve_id": "CVE-2026-25953",
        "repository": "https://github.com/FreeRDP/FreeRDP.git",
        "fix_commit": "1994e9844212a6dfe0ff12309fef520e888986b5",
        "allowed_groups": (
            {
                "path": "client/X11/xf_window.c",
                "patch_seeded_symbols": ("xf_AppUpdateWindowFromSurface",),
            },
        ),
        "rationale": (
            "This CVE is the AppUpdateWindowFromSurface lifetime repair in a "
            "shared multi-CVE FreeRDP commit."
        ),
        "evidence": (
            "The advisory and patch both identify "
            "xf_AppUpdateWindowFromSurface.  The other xf_window.c group and "
            "the joined xf_rail.c group repair different CVEs."
        ),
    },
    {
        "rule_id": "freerdp_cve_2026_25954_local_move_scope_v1",
        "cve_id": "CVE-2026-25954",
        "repository": "https://github.com/FreeRDP/FreeRDP.git",
        "fix_commit": "1994e9844212a6dfe0ff12309fef520e888986b5",
        "allowed_groups": (
            {
                "path": "client/X11/xf_rail.c",
                "patch_seeded_symbols": (
                    "xf_rail_send_activate",
                    "xf_rail_paint_surface",
                    "xf_rail_window_icon",
                    "xf_rail_window_cached_icon",
                    "xf_rail_server_local_move_size",
                    "xf_rail_server_min_max_info",
                    "xf_rail_get_window",
                    "xf_rail_return_window",
                ),
            },
        ),
        "rationale": (
            "This CVE is the local-move-size lifetime repair in a shared "
            "multi-CVE FreeRDP commit."
        ),
        "evidence": (
            "The advisory names xf_rail_server_local_move_size.  Extraction "
            "joins it to the exact xf_rail.c lifetime-helper group; the "
            "xf_window.c groups repair different CVEs."
        ),
    },
)


def _canonical_rules() -> list[dict[str, Any]]:
    return [
        {
            **{key: value for key, value in rule.items() if key != "allowed_groups"},
            "allowed_groups": [
                {
                    "path": group["path"],
                    "patch_seeded_symbols": list(group["patch_seeded_symbols"]),
                }
                for group in rule["allowed_groups"]
            ],
        }
        for rule in _RULES
    ]


def audited_scope_policy_descriptor() -> dict[str, Any]:
    """Return the exact rule-set identity persisted in candidate policy."""

    rules = _canonical_rules()
    payload = json.dumps(
        rules,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "policy": AUDITED_SCOPE_POLICY,
        "rules_sha256": hashlib.sha256(payload).hexdigest(),
        "rule_ids": [rule["rule_id"] for rule in rules],
    }


def audited_vul_scope_decision(
    association: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Return a positive-scope decision when an association matches a rule."""

    if not isinstance(association, Mapping):
        raise ValueError("association must be a mapping.")
    key = (
        association.get("cve_id"),
        association.get("repository"),
        association.get("fix_commit"),
    )
    matched = [
        rule
        for rule in _RULES
        if key == (rule["cve_id"], rule["repository"], rule["fix_commit"])
    ]
    if not matched:
        return None
    if len(matched) != 1:  # pragma: no cover - static rule invariant
        raise ValueError("Audited scope identity is ambiguous.")
    rule = matched[0]

    paths = {
        path
        for path in (association.get("old_path"), association.get("new_path"))
        if isinstance(path, str) and path
    }
    if not paths or any("\x00" in path or "\\" in path for path in paths):
        raise ValueError("Audited vul association has invalid source paths.")
    blocks = association.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("Audited vul association must contain source blocks.")
    seeded_symbols: list[str] = []
    for block in blocks:
        if not isinstance(block, Mapping):
            raise ValueError("Audited vul association block must be a mapping.")
        if block.get("patch_seeded") is not True:
            continue
        symbol = block.get("symbol")
        if not isinstance(symbol, str) or not symbol:
            seeded_symbols.append("<anonymous>")
        else:
            seeded_symbols.append(symbol)
    canonical_symbols = tuple(sorted(set(seeded_symbols)))
    allowed_group = next(
        (
            group
            for group in rule["allowed_groups"]
            if group["path"] in paths
            and tuple(sorted(group["patch_seeded_symbols"])) == canonical_symbols
        ),
        None,
    )
    descriptor = audited_scope_policy_descriptor()
    return {
        **descriptor,
        "rule_id": rule["rule_id"],
        "allowed": allowed_group is not None,
        "paths": sorted(paths),
        "patch_seeded_symbols": list(canonical_symbols),
        "rationale": rule["rationale"],
        "evidence": rule["evidence"],
    }


__all__ = [
    "AUDITED_SCOPE_POLICY",
    "audited_scope_policy_descriptor",
    "audited_vul_scope_decision",
]
