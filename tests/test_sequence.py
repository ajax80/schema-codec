from schema_codec.residual.varint import write_uvarint, read_uvarint
from schema_codec.residual.sequence import SequenceDeltaResidual as SD


def test_varint_roundtrip():
    for n in [0, 1, 127, 128, 300, 16384, 2**31]:
        buf = write_uvarint(n)
        val, pos = read_uvarint(buf, 0)
        assert val == n and pos == len(buf)


def test_identical_reference_is_tiny():
    ref = b"the quick brown fox jumps over the lazy dog" * 4
    r = SD.encode(ref, ref)
    assert SD.decode(r, ref) == ref
    assert len(r) < len(ref)


def test_small_edit_small_residual():
    ref = b"config:\n  swappiness: 60\n  zram: on\n" * 8
    data = ref.replace(b"60", b"100", 1)
    r = SD.encode(data, ref)
    assert SD.decode(r, ref) == data
    assert len(r) < len(data)


def test_disjoint_reference_roundtrips():
    ref = b"totally unrelated prior content here"
    data = b"brand new bytes with nothing in common!!"
    r = SD.encode(data, ref)
    assert SD.decode(r, ref) == data


def test_empty_reference():
    data = b"no prior at all"
    assert SD.decode(SD.encode(data, b""), b"") == data
