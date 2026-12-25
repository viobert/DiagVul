import copy
import pytest
from diagvul.training.packing import audit_packed_rows, expected_segment, segment_signature
from diagvul.training.recipes import ContractError


def segment(index, ids, masks):
    ids, masks=expected_segment(ids, masks, padding_multiple=8, pad_id=0, pack_size=32)
    return ids, masks, {"packed_signature": segment_signature(ids,masks), "source_index": index,
                       "lineage_sha256": str(index)*64, "segment_tokens": len(ids)-1,
                       "supervised_tokens": sum(masks[:-1])}


def test_exact_row_identity_survives_packing_and_reordering():
    a,am,ae=segment(0,[1,2,3,4],[0,0,1,1]); b,bm,be=segment(1,[8,9,10],[0,1,1])
    audit,lineage=audit_packed_rows([{"input_ids": b+a,"loss_mask": bm+am,"seq_start_id": [0,len(b)]}], [ae,be], pack_size=32,padding_multiple=8)
    assert audit["source_rows"]==2 and audit["logical_tokens"]==16
    assert audit["supervised_tokens"]==4
    assert [r["source_index"] for r in lineage]==[1,0]


@pytest.mark.parametrize("failure", ["missing", "duplicate", "changed_mask", "changed_token", "invalid_boundary"])
def test_counts_alone_cannot_accept_wrong_packed_rows(failure):
    a,am,ae=segment(0,[1,2,3,4],[0,0,1,1]); b,bm,be=segment(1,[8,9,10],[0,1,1])
    row={"input_ids":a+b,"loss_mask":am+bm,"seq_start_id":[0,len(a)]}
    if failure=="missing": row={"input_ids":a,"loss_mask":am,"seq_start_id":[0]}
    if failure=="duplicate": row["input_ids"]=a+a; row["loss_mask"]=am+am
    if failure=="changed_mask": row["loss_mask"][1]=0
    if failure=="changed_token": row["input_ids"][0]=33
    if failure=="invalid_boundary": row["seq_start_id"]=[1,len(a)]
    with pytest.raises(ContractError): audit_packed_rows([row],[ae,be],pack_size=32,padding_multiple=8)


def test_ambiguous_source_identity_and_truncation_refused():
    a,am,ae=segment(0,[1,2,3,4],[0,0,1,1])
    with pytest.raises(ContractError,match="Ambiguous"): audit_packed_rows([], [ae,ae],pack_size=32,padding_multiple=8)
    with pytest.raises(ContractError,match="exceeds"): expected_segment(list(range(33)),[0]+[1]*32,padding_multiple=8,pad_id=0,pack_size=32)
    with pytest.raises(ContractError,match="distinguish"): expected_segment([1,2],[1,1],padding_multiple=8,pad_id=0,pack_size=32)
