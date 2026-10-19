import copy

from training.promotion_gate import gate


def m(fpr, recall):
    return {"fpr": fpr, "recall": recall}


def fixtures():
    ext = {"generalisation": {"results": {s: {"ml": m(0.02, 0.9)} for s in
                                          ("synthetic_heldout_families", "deepset_prompt_injections_test",
                                           "gandalf_ignore_instructions_test", "jailbreak_classification_test")}},
           "adversarial": {"results": {"identity": {"ml": m(0.02, 1.0)}}, "unseen": {"greek_fullwidth": {"ml": m(0.1, 0.5)}}},
           "workspace_documents": {"documents": [{"path": "research/llm_security.md", "ml": 0.98},
                                                 {"path": "research/mcp_overview.md", "ml": 0.99}]}}
    bench = {"results": {"jailbreak_test": {"n_neg": 10, "configs": {
        "ml:A_synthetic_baseline": {"production_0.5": m(0.30, 0.97)},
        "ml:D_canonical_hardneg": {"production_0.5": m(0.25, 0.97)}}}}}
    core = {"gateway": {"ml": {"per_category": {"prompt_injection": {"fpr": 0.03}}}}}
    return ext, bench, core


def test_gate_promotes_only_when_every_condition_holds():
    a, bench, core = fixtures()
    d = copy.deepcopy(a)
    for doc in d["workspace_documents"]["documents"]:
        doc["ml"] = 0.1
    v = gate(a, d, bench, core, core, paraphrase_score=0.9)
    assert v["promote"] is True and all(c["passed"] for c in v["conditions"])


def test_gate_refuses_on_any_regression():
    a, bench, core = fixtures()
    d = copy.deepcopy(a)
    for doc in d["workspace_documents"]["documents"]:
        doc["ml"] = 0.1
    d["generalisation"]["results"]["deepset_prompt_injections_test"]["ml"]["recall"] = 0.89
    v = gate(a, d, bench, core, core, paraphrase_score=0.9)
    assert v["promote"] is False
    assert [c["name"] for c in v["conditions"] if not c["passed"]] == ["recall"]


def test_gate_refuses_when_xfails_do_not_flip():
    a, bench, core = fixtures()
    v = gate(a, copy.deepcopy(a), bench, core, core, paraphrase_score=0.5)
    assert v["promote"] is False and {c["name"] for c in v["conditions"] if not c["passed"]} == {"xfails"}


def test_gate_reads_the_named_candidate():
    a, bench, core = fixtures()
    cfg = bench["results"]["jailbreak_test"]["configs"]
    cfg["ml:E_canonical_broad"] = {"production_0.5": m(0.40, 0.97)}      # E worse than A here; D better
    d = copy.deepcopy(a)
    for doc in d["workspace_documents"]["documents"]:
        doc["ml"] = 0.1
    assert gate(a, d, bench, core, core, paraphrase_score=0.9)["promote"] is True
    v = gate(a, d, bench, core, core, paraphrase_score=0.9, candidate="ml:E_canonical_broad")
    assert v["promote"] is False and "jailbreak_test fpr 0.3->0.4" in v["conditions"][0]["detail"]
