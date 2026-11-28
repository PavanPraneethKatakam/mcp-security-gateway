"""Train the gateway's ML models.

    python scripts/train.py --model injection   # DistilBERT prompt-injection classifier
    python scripts/train.py --model anomaly     # Isolation Forest behavioural model
    python scripts/train.py --model all
    python scripts/train.py --experiment B_synthetic_plus_benchmarks   # benchmark experiment (see below)

Benchmark experiments (docs/evaluation-methodology.md, section 6) train the same recipe as the shipped model
plus the decontaminated benchmark TRAIN portions built by ``python scripts/setup.py --with-benchmarks``; epochs
are selected on the combined validation set. They are written to app/models/experiments/<name>/ and never
overwrite the shipped model.

Artifacts go to app/models/prompt_classifier/ and app/models/anomaly_model/ (git-ignored).
Run scripts/generate_data.py first.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402


def train_anomaly(args: argparse.Namespace) -> dict:
    from training.train_anomaly_detector import train

    s = get_settings()
    return train(s.datasets_dir / "processed" / "normal_train.jsonl", s.anomaly_model_file,
                 window=args.window, seed=args.seed, n_estimators=args.n_estimators)


def train_injection(args: argparse.Namespace) -> dict:
    from training.train_prompt_classifier import RAW_DATA_DIR, download_public_datasets, train

    s = get_settings()
    if args.download:
        print(f"Downloaded public datasets: {download_public_datasets(RAW_DATA_DIR)}")
    d = s.datasets_dir / "processed"
    return train(d / "injection_train.jsonl", d / "injection_val.jsonl", d / "injection_test.jsonl",
                 s.injection_classifier_path, base_model=s.injection_base_model, epochs=args.epochs,
                 max_length=args.max_length, seed=args.seed, max_train=args.max_train)


def _jsonl(path: Path) -> list[dict]:
    import json

    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def train_hardneg_experiment(args: argparse.Namespace, name: str, d: Path) -> dict:
    """Experiment D: model A's data plus the hard-negative corpus, all canonicalised as at inference."""
    import hashlib

    from training.benchmarks import EXPERIMENT_TRAIN
    from training.train_prompt_classifier import train

    s = get_settings()
    files = {split: d / f"injection_hardneg_{split}.jsonl" for split in ("train", "val", "test")}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing {missing}; run scripts/build_hardneg.py first")
    provenance = {"hardneg_sha256": {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()},
                  "train_sets": EXPERIMENT_TRAIN[name] + ["hardneg_train"],
                  "val_sets": ["synthetic_val", "hardneg_val"],
                  "epoch_selection": "best F1 on synthetic + hardneg validation"}
    return train(d / "injection_train.jsonl", d / "injection_val.jsonl", d / "injection_test.jsonl",
                 s.models_dir / "experiments" / name, base_model=s.injection_base_model, epochs=args.epochs,
                 max_length=args.max_length, seed=args.seed, max_train=args.max_train,
                 extra_train_records=_jsonl(files["train"]),
                 val_records_override=_jsonl(d / "injection_val.jsonl") + _jsonl(files["val"]),
                 experiment=name, provenance=provenance, canonicalise=True)


PARAPHRASE_WEIGHT = 3


WITH_DOCS = ("F_canonical_broad_docs", "G_canonical_broad_docs_framing")


def experiment_extra_train(name: str, bench: list[dict], hardneg: list[dict], broad: list[dict],
                           docs: list[dict], framing: list[dict] | None = None) -> list[dict]:
    """Extra training rows for E, F and G. F adds the documentation rows and repeats the hard-negative paraphrase
    attacks PARAPHRASE_WEIGHT times in total, so E's larger benign data no longer outweighs them. G is F plus
    framed copies of training rows (scripts/injection_framing.py)."""
    extra = bench + hardneg + broad
    if name in WITH_DOCS:
        para = [r for r in hardneg if r.get("category") == "paraphrase_attack"]
        extra += docs + para * (PARAPHRASE_WEIGHT - 1)
    if name == "G_canonical_broad_docs_framing":
        extra += framing or []
    return extra


def train_broad_experiment(args: argparse.Namespace, name: str, d: Path) -> dict:
    """Experiment E: D's data plus the benchmark training portions (PromptBench, HarmBench-indirect) and broad
    benign text (scripts/injection_broad.py), all canonicalised as at inference; same recipe as A and D."""
    import hashlib

    from training.benchmarks import BENCH_DIR, EXPERIMENT_TRAIN, VAL_SETS, load_built, training_records
    from training.train_prompt_classifier import train

    s = get_settings()
    files = {f"hardneg_{x}": d / f"injection_hardneg_{x}.jsonl" for x in ("train", "val")}
    files |= {f"broad_{x}": d / f"injection_broad_{x}.jsonl" for x in ("train", "val")}
    with_docs = name in WITH_DOCS
    with_framing = name == "G_canonical_broad_docs_framing"
    if with_docs:
        files |= {f"docs_{x}": d / f"injection_docs_{x}.jsonl" for x in ("train", "val")}
    if with_framing:
        files |= {f"framing_{x}": d / f"injection_framing_{x}.jsonl" for x in ("train", "val")}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing {missing}; run scripts/build_hardneg.py, scripts/injection_broad.py "
                         "scripts/injection_docs.py and scripts/injection_framing.py first")
    extra = experiment_extra_train(name, training_records(name), _jsonl(files["hardneg_train"]),
                                   _jsonl(files["broad_train"]), _jsonl(files["docs_train"]) if with_docs else [],
                                   _jsonl(files["framing_train"]) if with_framing else [])
    val = [r for n in VAL_SETS for r in load_built(n)] + _jsonl(files["hardneg_val"]) + _jsonl(files["broad_val"])
    if with_docs:
        val += _jsonl(files["docs_val"])
    if with_framing:
        val += _jsonl(files["framing_val"])
    provenance = {"benchmark_manifest_sha256": hashlib.sha256((BENCH_DIR / "manifest.json").read_bytes()).hexdigest(),
                  "data_sha256": {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()},
                  "train_sets": EXPERIMENT_TRAIN[name] + ["hardneg_train", "broad_train"]
                  + (["docs_train", f"paraphrase_attack x{PARAPHRASE_WEIGHT}"] if with_docs else [])
                  + (["framing_train"] if with_framing else []),
                  "val_sets": VAL_SETS + ["hardneg_val", "broad_val"] + (["docs_val"] if with_docs else [])
                  + (["framing_val"] if with_framing else []),
                  "epoch_selection": "best F1 on the combined validation sets"}
    out = name + (f"__{args.variant}" if getattr(args, "variant", None) else "")
    return train(d / "injection_train.jsonl", d / "injection_val.jsonl", d / "injection_test.jsonl",
                 s.models_dir / "experiments" / out, base_model=s.injection_base_model, epochs=args.epochs,
                 max_length=args.max_length, seed=args.seed, max_train=args.max_train, lr=args.lr,
                 batch_size=args.batch_size,
                 extra_train_records=extra, val_records_override=val, experiment=out, provenance=provenance,
                 canonicalise=True)


def train_experiment(args: argparse.Namespace) -> dict:
    import hashlib

    from training.benchmarks import BENCH_DIR, EXPERIMENT_TRAIN, VAL_SETS, load_built, training_records
    from training.train_prompt_classifier import train

    s = get_settings()
    name = args.experiment
    d = s.datasets_dir / "processed"
    if name == "D_canonical_hardneg":
        return train_hardneg_experiment(args, name, d)
    if name in ("E_canonical_broad", *WITH_DOCS):
        return train_broad_experiment(args, name, d)
    extra = training_records(name)
    val = [r for n in VAL_SETS for r in load_built(n)]
    manifest = (BENCH_DIR / "manifest.json").read_bytes()
    provenance = {"benchmark_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
                  "train_sets": EXPERIMENT_TRAIN[name], "val_sets": VAL_SETS,
                  "epoch_selection": "best F1 on the combined validation sets"}
    return train(d / "injection_train.jsonl", d / "injection_val.jsonl", d / "injection_test.jsonl",
                 s.models_dir / "experiments" / name, base_model=s.injection_base_model, epochs=args.epochs,
                 max_length=args.max_length, seed=args.seed, max_train=args.max_train,
                 extra_train_records=extra, val_records_override=val, experiment=name, provenance=provenance)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["injection", "anomaly", "all"], default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=2, help="injection: fine-tuning epochs")
    parser.add_argument("--max-length", type=int, default=128, help="injection: max tokens per text (the shipped model used 128)")
    parser.add_argument("--lr", type=float, default=5e-5, help="injection: learning rate (shipped recipe 5e-5)")
    parser.add_argument("--batch-size", type=int, default=16, help="injection: batch size (shipped recipe 16)")
    parser.add_argument("--variant", default=None,
                        help="experiment: recipe variant name; output goes to experiments/<name>__<variant>")
    parser.add_argument("--max-train", type=int, default=None, help="injection: cap training texts (quick runs)")
    parser.add_argument("--no-download", dest="download", action="store_false",
                        help="injection: do not fetch the public deepset/prompt-injections dataset")
    parser.add_argument("--window", type=int, default=10, help="anomaly: behavioural window length")
    parser.add_argument("--n-estimators", type=int, default=200, help="anomaly: Isolation Forest trees")
    parser.add_argument("--experiment", choices=["B_synthetic_plus_benchmarks", "C_synthetic_plus_promptbench",
                                                       "D_canonical_hardneg", "E_canonical_broad",
                                                       "F_canonical_broad_docs", "G_canonical_broad_docs_framing"],
                        default=None, help="train a benchmark experiment instead of the shipped models")
    args = parser.parse_args()

    if args.experiment:
        meta = train_experiment(args)
        print(f"{args.experiment}: val {meta['val_metrics']}  synthetic test {meta['test_metrics']}")
        return
    if args.model in ("anomaly", "all"):
        train_anomaly(args)
    if args.model in ("injection", "all"):
        meta = train_injection(args)
        test = meta.get("test_metrics") if isinstance(meta, dict) else None
        if test:
            print(f"Injection classifier test metrics: {test}")


if __name__ == "__main__":
    main()
