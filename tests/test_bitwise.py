from schema_codec.residual.bitwise import BitwiseResidual


def test_roundtrip_equal_len():
    data = bytes(range(256))
    exp = bytes((b + 7) % 256 for b in range(256))
    r = BitwiseResidual.encode(data, exp)
    assert BitwiseResidual.decode(r, exp) == data


def test_perfect_prediction_is_zeros():
    data = b"identical bytes"
    r = BitwiseResidual.encode(data, data)
    assert r == bytes(len(data))
    assert BitwiseResidual.decode(r, data) == data


def test_short_expectation_zero_extended():
    data = b"abcdef"
    exp = b"ab"
    r = BitwiseResidual.encode(data, exp)
    assert len(r) == len(data)
    assert BitwiseResidual.decode(r, exp) == data


def test_long_expectation_truncated():
    data = b"xy"
    exp = b"xyzzzz"
    assert BitwiseResidual.decode(BitwiseResidual.encode(data, exp), exp) == data
