import pytest
from schema_codec.header import (
    pack_header, unpack_header, BadHeader,
    MAGIC, HEADER_LEN, FLAG_RAW_PASSTHROUGH, FLAG_NULL_SCHEMA,
)


def test_pack_len_is_11():
    assert len(pack_header(0, 1, 2)) == HEADER_LEN == 11


def test_roundtrip():
    h = pack_header(FLAG_NULL_SCHEMA, 0xAABBCCDD, 0x11223344)
    assert unpack_header(h) == (FLAG_NULL_SCHEMA, 0xAABBCCDD, 0x11223344)


def test_flags_distinct():
    assert FLAG_RAW_PASSTHROUGH != FLAG_NULL_SCHEMA


def test_bad_magic_raises():
    bad = b"\x00\x00" + pack_header(0, 1, 2)[2:]
    with pytest.raises(BadHeader):
        unpack_header(bad)


def test_short_buffer_raises():
    with pytest.raises(BadHeader):
        unpack_header(b"\x53\x43\x00")
