from schema_codec.telemetry import loss_metric, LossMetric


def test_ratio_and_bps():
    m = loss_metric(raw_size=1000, frame_size=100)
    assert abs(m.ratio - 0.1) < 1e-9
    assert abs(m.bits_per_symbol - 0.8) < 1e-9
    assert m.drift is False


def test_drift_flag():
    assert loss_metric(1000, 980).drift is True
    assert loss_metric(1000, 949).drift is False


def test_zero_raw_guarded():
    m = loss_metric(0, 11)
    assert m.ratio == 0.0 and m.drift is False


def test_is_dataclass_instance():
    assert isinstance(loss_metric(10, 5), LossMetric)
