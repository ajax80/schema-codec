from dataclasses import dataclass


@dataclass
class LossMetric:
    raw_size: int
    frame_size: int
    ratio: float
    bits_per_symbol: float
    drift: bool


def loss_metric(raw_size: int, frame_size: int, drift_threshold: float = 0.95) -> LossMetric:
    ratio = 0.0 if raw_size == 0 else frame_size / raw_size
    return LossMetric(
        raw_size=raw_size,
        frame_size=frame_size,
        ratio=ratio,
        bits_per_symbol=8 * ratio,
        drift=ratio >= drift_threshold,
    )
