from schema_codec.schema import PredictorKind, Cdf, SchemaMismatch


def test_predictor_kinds():
    assert {k.name for k in PredictorKind} == {"BITWISE", "SEQUENCE_DELTA", "PROBABILISTIC"}


def test_cdf_shape():
    c = Cdf(cum_freqs=[0, 3, 5], total=5)
    assert c.total == 5 and c.cum_freqs[-1] == 5


def test_mismatch_is_exception():
    assert issubclass(SchemaMismatch, Exception)
