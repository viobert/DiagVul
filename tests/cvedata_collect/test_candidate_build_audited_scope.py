from __future__ import annotations

from typing import Any

from diagvul.collection.candidate_build.audited_scope import (
    AUDITED_SCOPE_POLICY,
    audited_scope_policy_descriptor,
    audited_vul_scope_decision,
)


def _association(
    *,
    cve_id: str,
    repository: str,
    fix_commit: str,
    path: str,
    seeded_symbols: tuple[str, ...],
) -> dict[str, Any]:
    return {
        "cve_id": cve_id,
        "repository": repository,
        "fix_commit": fix_commit,
        "old_path": path,
        "new_path": path,
        "blocks": [
            {
                "patch_seeded": True,
                "symbol": symbol,
            }
            for symbol in seeded_symbols
        ],
    }


def test_policy_descriptor_is_canonical_and_binds_every_rule() -> None:
    descriptor = audited_scope_policy_descriptor()

    assert descriptor["policy"] == AUDITED_SCOPE_POLICY
    assert len(descriptor["rules_sha256"]) == 64
    expected_rule_ids = [
        "libusb_cve_2026_23679_version_only_nonrepair_v1",
        "opensc_cve_2025_66038_atr_metadata_nonrepair_v1",
        "golioth_cve_2026_23747_nonrepair_reorganization_v1",
        "nanonng_cve_2026_25627_log_move_nonrepair_v1",
        "kernel_cve_2025_71296_kunit_only_3f41307d589c_v1",
        "kernel_cve_2025_71296_kunit_only_8baeee2c1c0c_v1",
        "kernel_cve_2025_71296_kunit_only_cdf8bbbd9017_v1",
        "kernel_cve_2025_71298_kunit_only_07cfcab370da_v1",
        "kernel_cve_2025_71298_kunit_only_607d07d8cc0b_v1",
        "kernel_cve_2025_71298_kunit_only_9cc77691b5fd_v1",
        "kernel_cve_2025_71301_kunit_only_6b953d92f2f2_v1",
        "kernel_cve_2025_71301_kunit_only_cda83b099f11_v1",
        "kernel_cve_2025_71301_kunit_only_e7b7022f11d3_v1",
        "esp_idf_cve_2026_25532_wps_60f992a26de1_v1",
        "esp_idf_cve_2026_25532_wps_6f6766f917bc_v1",
        "esp_idf_cve_2026_25532_wps_73a587d42a57_v1",
        "esp_idf_cve_2026_25532_wps_b209fae993d7_v1",
        "esp_idf_cve_2026_25532_wps_b88befde6b5a_v1",
        "esp_idf_cve_2026_25532_wps_cad36beb4cde_v1",
        "esp_idf_cve_2026_25532_wps_de28801e8ea6_v1",
    ]
    expected_rule_ids.extend(
        f"esp_idf_{cve_id.lower().replace('-', '_')}_protocomm_"
        f"{fix_commit[:12]}_v1"
        for cve_id in ("CVE-2026-25507", "CVE-2026-25508")
        for fix_commit in (
            "0540c85140c2c06c0cbecc8843277ea676d5c4a9",
            "1ff264abf2504cade46f0ce3a03f821310bcf6d7",
            "47552ff4fd824caf38215468ebd2f31fb5f36d70",
            "4c3fdcd316f780bab4ae5aa73c9626ea9fe24ac6",
            "894c28afe3f2f8f31ff25b64191883517dddb5cf",
            "cde7b7362adc15638c141c249681cbe5d23de663",
            "dba9a7dc01e4dab14c77d328f6a6f46369aeee63",
        )
    )
    expected_rule_ids.extend(
        [
        "libjwt_cve_2026_33996_jwk_null_parse_v1",
        "open_iscsi_cve_2026_44943_iqn_path_scope_v1",
        "open_iscsi_cve_2026_44944_control_socket_scope_v1",
        "yaml_syck_cve_2026_13713_anchor_node_scope_v1",
        "freerdp_cve_2026_25952_minmax_scope_v1",
        "freerdp_cve_2026_25953_surface_update_scope_v1",
        "freerdp_cve_2026_25954_local_move_scope_v1",
        ]
    )
    assert descriptor["rule_ids"] == expected_rule_ids
    assert audited_scope_policy_descriptor() == descriptor


def test_libjwt_rule_is_positive_only() -> None:
    common = {
        "cve_id": "CVE-2026-33996",
        "repository": "https://github.com/benmcollins/libjwt.git",
        "fix_commit": "cfd890286fa49ae61b534c937c9f0428b5c6034c",
    }
    accepted = audited_vul_scope_decision(
        _association(
            **common,
            path="libjwt/openssl/jwk-parse.c",
            seeded_symbols=("set_one_octet",),
        )
    )
    wrong_file = audited_vul_scope_decision(
        _association(
            **common,
            path="libjwt/jwks-curl.c",
            seeded_symbols=("header_cb", "JWKS_MAX_RESPONSE_SIZE"),
        )
    )
    changed_extraction = audited_vul_scope_decision(
        _association(
            **common,
            path="libjwt/openssl/jwk-parse.c",
            seeded_symbols=("openssl_process_rsa",),
        )
    )

    assert accepted is not None and accepted["allowed"] is True
    assert wrong_file is not None and wrong_file["allowed"] is False
    assert changed_extraction is not None and changed_extraction["allowed"] is False


def test_open_iscsi_rules_separate_the_two_cve_repairs() -> None:
    repository = "https://github.com/open-iscsi/open-iscsi.git"
    fix_commit = "668ca1df9c9a1e9bdd5c999ae1d67c9c8909237e"
    iqn_group = _association(
        cve_id="CVE-2026-44943",
        repository=repository,
        fix_commit=fix_commit,
        path="usr/discovery.c",
        seeded_symbols=("add_target_record",),
    )
    socket_group = _association(
        cve_id="CVE-2026-44944",
        repository=repository,
        fix_commit=fix_commit,
        path="iscsiuio/src/unix/iscsid_ipc.c",
        seeded_symbols=("iscsid_loop",),
    )

    assert audited_vul_scope_decision(iqn_group)["allowed"] is True
    assert audited_vul_scope_decision(socket_group)["allowed"] is True

    iqn_group["cve_id"] = "CVE-2026-44944"
    socket_group["cve_id"] = "CVE-2026-44943"
    assert audited_vul_scope_decision(iqn_group)["allowed"] is False
    assert audited_vul_scope_decision(socket_group)["allowed"] is False


def test_golioth_reorganization_has_no_valid_vulnerability_group() -> None:
    common = {
        "cve_id": "CVE-2026-23747",
        "repository": "https://github.com/golioth/golioth-firmware-sdk.git",
        "fix_commit": "48f521bcc0187ada2b9cbdad31dc380e6c7b7332",
    }
    unrelated_pairable_group = _association(
        **common,
        path="src/golioth_remote_shell.c",
        seeded_symbols=("<anonymous>",),
    )
    hypothetical_payload_group = _association(
        **common,
        path="src/golioth_payload_utils.c",
        seeded_symbols=("golioth_payload_as_int",),
    )

    for association in (unrelated_pairable_group, hypothetical_payload_group):
        decision = audited_vul_scope_decision(association)
        assert decision is not None
        assert decision["allowed"] is False
        assert decision["rule_id"] == (
            "golioth_cve_2026_23747_nonrepair_reorganization_v1"
        )


def test_version_only_and_unrelated_log_commits_have_no_vul_group() -> None:
    associations = (
        _association(
            cve_id="CVE-2025-66038",
            repository="https://github.com/OpenSC/OpenSC.git",
            fix_commit="6db171bcb6fd7cb3b51098fefbb3b28e44f0a79c",
            path="src/libopensc/card-idprime.c",
            seeded_symbols=("idprime_atrs",),
        ),
        _association(
            cve_id="CVE-2026-23679",
            repository="https://github.com/libusb/libusb.git",
            fix_commit="578ab76b4c434f8b204137ab6d7310689c7a9704",
            path="libusb/version_nano.h",
            seeded_symbols=("LIBUSB_NANO",),
        ),
        _association(
            cve_id="CVE-2026-25627",
            repository="https://github.com/nanomq/NanoNNG.git",
            fix_commit="e80b30bad6d855593a68d18f2785bfaca6faf09e",
            path="src/sp/transport/mqtts/broker_tls.c",
            seeded_symbols=("tlstran_pipe_fini",),
        ),
    )

    for association in associations:
        decision = audited_vul_scope_decision(association)
        assert decision is not None
        assert decision["allowed"] is False


def test_embedded_kernel_kunit_only_backports_have_no_vul_group() -> None:
    repository = (
        "https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git"
    )
    fixes = (
        ("CVE-2025-71296", "3f41307d589c2f25d556d47b165df808124cd0c4"),
        ("CVE-2025-71296", "8baeee2c1c0cdb3a8eac3b8f38156cce6ee1a69f"),
        ("CVE-2025-71296", "cdf8bbbd9017adcfb91ad9a902198d4b507719a9"),
        ("CVE-2025-71298", "07cfcab370da06f26c273306571cbb0bfa3b9c52"),
        ("CVE-2025-71298", "607d07d8cc0b835a8701259f08a03dc149b79b4f"),
        ("CVE-2025-71298", "9cc77691b5fd615625955cedf726da57543088f1"),
        ("CVE-2025-71301", "6b953d92f2f29e74b125617c6f00300fa1bed97e"),
        ("CVE-2025-71301", "cda83b099f117f2a28a77bf467af934cb39e49cf"),
        ("CVE-2025-71301", "e7b7022f11d3cf281c726117478696b83681bf11"),
    )

    for cve_id, fix_commit in fixes:
        decision = audited_vul_scope_decision(
            _association(
                cve_id=cve_id,
                repository=repository,
                fix_commit=fix_commit,
                path="drivers/gpu/drm/drm_gem_shmem_helper.c",
                seeded_symbols=("<anonymous>",),
            )
        )
        assert decision is not None
        assert decision["allowed"] is False


def test_esp_idf_release_commits_retain_only_the_wps_repair() -> None:
    repository = "https://github.com/espressif/esp-idf.git"
    wps_path = "components/wpa_supplicant/esp_supplicant/src/esp_wps.c"
    for fix_commit in (
        "60f992a26de17bb5406f2149a2f8282dd7ad1c59",
        "6f6766f917bc940ffbcc97eac4765a6ab15d5f79",
        "73a587d42a57ece1962b6a4c530b574600650f63",
        "b209fae993d795255827ce6b2b0d6942a377f5d4",
        "b88befde6b5addcdd8d7373ce55c8052dea1e855",
        "cad36beb4cde27abcf316cd90d8d8dddbc6f213a",
        "de28801e8ea6a736b6f0db6fc0c682739363bb41",
    ):
        common = {
            "cve_id": "CVE-2026-25532",
            "repository": repository,
            "fix_commit": fix_commit,
        }
        wps = audited_vul_scope_decision(
            _association(
                **common,
                path=wps_path,
                seeded_symbols=(
                    "wps_enrollee_process_msg_frag",
                    "wps_process_wps_mX_req",
                ),
            )
        )
        dpp = audited_vul_scope_decision(
            _association(
                **common,
                path="components/wpa_supplicant/esp_supplicant/src/esp_dpp.c",
                seeded_symbols=("gas_query_resp_rx",),
            )
        )
        assert wps is not None and wps["allowed"] is True
        assert dpp is not None and dpp["allowed"] is False


def test_esp_idf_protocomm_rules_separate_shared_repairs() -> None:
    repository = "https://github.com/espressif/esp-idf.git"
    ble_path = "components/protocomm/src/transports/protocomm_ble.c"
    nimble_path = "components/protocomm/src/transports/protocomm_nimble.c"
    base_ble_symbols = (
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
    nimble_symbols = (
        "protocomm_ble_transport_active",
        "uuid128_to_handler",
        "gatt_svr_dsc_access",
        "gatt_svr_chr_access",
        "transport_simple_ble_disconnect",
        "transport_simple_ble_connect",
        "transport_simple_ble_set_mtu",
    )
    fixes = (
        ("0540c85140c2c06c0cbecc8843277ea676d5c4a9", False),
        ("1ff264abf2504cade46f0ce3a03f821310bcf6d7", False),
        ("47552ff4fd824caf38215468ebd2f31fb5f36d70", False),
        ("4c3fdcd316f780bab4ae5aa73c9626ea9fe24ac6", True),
        ("894c28afe3f2f8f31ff25b64191883517dddb5cf", False),
        ("cde7b7362adc15638c141c249681cbe5d23de663", True),
        ("dba9a7dc01e4dab14c77d328f6a6f46369aeee63", True),
    )

    for fix_commit, includes_start in fixes:
        ble_symbols = base_ble_symbols + (
            ("protocomm_ble_start",) if includes_start else ()
        )
        for cve_id in ("CVE-2026-25507", "CVE-2026-25508"):
            common = {
                "cve_id": cve_id,
                "repository": repository,
                "fix_commit": fix_commit,
            }
            ble = audited_vul_scope_decision(
                _association(
                    **common,
                    path=ble_path,
                    seeded_symbols=ble_symbols,
                )
            )
            nimble = audited_vul_scope_decision(
                _association(
                    **common,
                    path=nimble_path,
                    seeded_symbols=nimble_symbols,
                )
            )
            stop_only = audited_vul_scope_decision(
                _association(
                    **common,
                    path=nimble_path,
                    seeded_symbols=("protocomm_ble_stop",),
                )
            )
            config_only = audited_vul_scope_decision(
                _association(
                    **common,
                    path="components/protocomm/include/transports/protocomm_ble.h",
                    seeded_symbols=("protocomm_ble_config_t",),
                )
            )

            assert ble is not None and ble["allowed"] is True
            assert nimble is not None
            assert nimble["allowed"] is (cve_id == "CVE-2026-25507")
            assert stop_only is not None
            assert stop_only["allowed"] is (cve_id == "CVE-2026-25507")
            assert config_only is not None and config_only["allowed"] is False


def test_yaml_syck_rule_separates_four_repairs_in_one_commit() -> None:
    common = {
        "cve_id": "CVE-2026-13713",
        "repository": "https://github.com/toddr/YAML-Syck.git",
        "fix_commit": "44c90a109ec3215ee7ce747bd11209835e123d8b",
    }
    allowed = (
        (
            "handler.c",
            (
                "syck_hdlr_add_anchor",
                "syck_retire_node",
                "syck_hdlr_remove_anchor",
            ),
        ),
    )
    rejected = (
        ("handler.c", ("syck_hdlr_get_anchor",)),
        ("emitter.c", ("syck_base64dec",)),
        ("token.c", ("NEWLINE",)),
        ("syck.h", ("_syck_parser",)),
        ("syck_.c", ("syck_new_parser",)),
        ("syck_.c", ("syck_st_free_nodes", "syck_st_free_retired")),
        ("syck_.c", ("syck_st_free",)),
    )

    for path, symbols in allowed:
        decision = audited_vul_scope_decision(
            _association(**common, path=path, seeded_symbols=symbols)
        )
        assert decision is not None and decision["allowed"] is True
    for path, symbols in rejected:
        decision = audited_vul_scope_decision(
            _association(**common, path=path, seeded_symbols=symbols)
        )
        assert decision is not None and decision["allowed"] is False


def test_freerdp_rule_maps_each_cve_to_only_its_repair_group() -> None:
    common = {
        "repository": "https://github.com/FreeRDP/FreeRDP.git",
        "fix_commit": "1994e9844212a6dfe0ff12309fef520e888986b5",
    }
    rail_symbols = (
        "xf_rail_send_activate",
        "xf_rail_paint_surface",
        "xf_rail_window_icon",
        "xf_rail_window_cached_icon",
        "xf_rail_server_local_move_size",
        "xf_rail_server_min_max_info",
        "xf_rail_get_window",
        "xf_rail_return_window",
    )
    groups = {
        "rail": ("client/X11/xf_rail.c", rail_symbols),
        "surface": (
            "client/X11/xf_window.c",
            ("xf_AppUpdateWindowFromSurface",),
        ),
        "unrelated_window": (
            "client/X11/xf_window.c",
            ("xf_AppWindowFromX11Window",),
        ),
    }
    expected = {
        "CVE-2026-25952": "rail",
        "CVE-2026-25953": "surface",
        "CVE-2026-25954": "rail",
    }

    for cve_id, expected_group in expected.items():
        for group_name, (path, symbols) in groups.items():
            decision = audited_vul_scope_decision(
                _association(
                    cve_id=cve_id,
                    path=path,
                    seeded_symbols=symbols,
                    **common,
                )
            )
            assert decision is not None
            assert decision["allowed"] is (group_name == expected_group)


def test_unreviewed_commit_has_no_manual_decision() -> None:
    association = _association(
        cve_id="CVE-2026-00001",
        repository="https://github.com/example/project.git",
        fix_commit="a" * 40,
        path="src/example.c",
        seeded_symbols=("repair",),
    )
    assert audited_vul_scope_decision(association) is None
