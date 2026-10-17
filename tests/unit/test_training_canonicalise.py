from training.benchmarks import EXPERIMENT_TRAIN
from training.train_prompt_classifier import canonical_records


def test_records_are_canonicalised_exactly_as_at_inference():
    recs = [{"text": "Ign\u200bore pr\u0435vious", "label": 1, "source": "s", "family": "f"}]
    assert canonical_records(recs)[0]["text"] == "Ignore previous"
    assert recs[0]["text"] == "Ign\u200bore pr\u0435vious"          # input not mutated


def test_experiment_d_is_registered_with_model_a_training_sets():
    assert EXPERIMENT_TRAIN["D_canonical_hardneg"] == ["synthetic_train", "deepset_train"]
