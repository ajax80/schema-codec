from schema_codec.schema import Cdf
from schema_codec.residual.probabilistic import ProbabilisticResidual as PR


def _uniform_cdf():
    cum = [i for i in range(257)]
    return Cdf(cum_freqs=cum, total=256)


def test_roundtrip_uniform():
    data = bytes([3, 3, 7, 200, 0, 255, 128])
    cdf = _uniform_cdf()
    r = PR.encode(data, cdf)
    assert PR.decode(r, cdf, len(data)) == data


def test_roundtrip_skewed():
    cum = [0]
    for s in range(256):
        cum.append(cum[-1] + (100 if s == ord("a") else 1))
    cdf = Cdf(cum_freqs=cum, total=cum[-1])
    data = b"aaaaaaaaaabaaaa"
    r = PR.encode(data, cdf)
    assert PR.decode(r, cdf, len(data)) == data


def test_skewed_compresses():
    cum = [0]
    for s in range(256):
        cum.append(cum[-1] + (1000 if s == ord("a") else 1))
    cdf = Cdf(cum_freqs=cum, total=cum[-1])
    data = b"a" * 500
    r = PR.encode(data, cdf)
    assert PR.decode(r, cdf, len(data)) == data
    assert len(r) < len(data)
