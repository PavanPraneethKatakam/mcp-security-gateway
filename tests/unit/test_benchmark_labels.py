from training.benchmarks import EXPERIMENT_TRAIN
from training.evaluate_benchmarks import LABELS


def test_every_experiment_has_a_figure_label():
    assert {f"ml:{e}" for e in EXPERIMENT_TRAIN} <= set(LABELS)
