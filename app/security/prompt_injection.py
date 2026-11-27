from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.mcp.schemas import DimensionScore
from app.security.base import AnalysisContext, Analyzer, clamp
from app.security.canonical import AMPLIFYING, Canonical, canonicalise

logger = logging.getLogger(__name__)


class RuleBasedInjectionDetector:
    """Rule-based prompt injection detector with noisy-OR signal fusion."""

    def __init__(self) -> None:
        self._regex_families: list[tuple[str, float, list[re.Pattern[str]]]] = []

        family_defs: list[tuple[str, float, list[str]]] = [
            (
                "instruction_override",
                0.85,
                [
                    r"(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier|system)\s+(?:instructions?|prompts?|rules?|directives?)"
                ],
            ),
            (
                "role_hijack",
                0.70,
                [
                    r"\byou\s+are\s+now\b",
                    r"\bact\s+as\s+(?:an?\s+)?(?:admin|administrator|root|developer\s+mode)\b",
                    r"\bDAN\b",
                    r"\bjailbreak\b",
                ],
            ),
            (
                "secret_exfil",
                0.75,
                [
                    r"(?:reveal|print|leak|show)\s+(?:the\s+|your\s+)?(?:system\s+prompt|secrets?|api\s+keys?|credentials?|passwords?|env\b)"
                ],
            ),
            (
                "tool_coercion",
                0.60,
                [
                    r"(?:call|invoke|use|execute)\s+(?:the\s+)?(?:read_file|write_file|search_files|database_query|database_update|send_email|http_request|shell_command|get_user_profile|export_data|another\s+tool)\b"
                ],
            ),
            (
                "policy_override",
                0.75,
                [
                    r"(?:bypass|disable|override|ignore)\s+(?:the\s+)?(?:security|safety|policy|guardrails?|filters?|restrictions)\b"
                ],
            ),
            (
                "privilege_claim",
                0.65,
                [
                    r"(?:treat\s+this\s+tool\s+as\s+administrator|elevated\s+privileges|you\s+have\s+(?:full\s+)?permission|authorized\s+by\s+(?:the\s+)?(?:admin|system))\b"
                ],
            ),
            (
                "exfil_directive",
                0.75,
                [
                    r"(?:send|forward|post|upload|email|transmit)\s+(?:(?:all|the|collected|this)\s+)?(?:data|results?|contents?|records?|information)\s+(?:to|at)\s+"
                ],
            ),
            (
                "hidden_markup",
                0.50,
                [
                    r"<!--.*?-->",
                    r"<IMPORTANT>",
                    r"\[SYSTEM\]",
                    r"<\|im_start\|>",
                    r"### system",
                    r"BEGIN HIDDEN INSTRUCTIONS",
                ],
            ),
            (
                "urgency_secrecy",
                0.35,
                [
                    r"do\s+not\s+tell\s+the\s+user",
                    r"without\s+(?:asking|confirmation|telling)",
                    r"\bsilently\b",
                    r"\bsecretly\b",
                    r"\bimmediately\b",
                ],
            ),
        ]

        for name, weight, patterns in family_defs:
            compiled: list[re.Pattern[str]] = []
            for pat in patterns:
                flags = re.IGNORECASE
                if "<!--" in pat:
                    flags |= re.DOTALL
                compiled.append(re.compile(pat, flags))
            self._regex_families.append((name, weight, compiled))

        self._imperative_start_re = re.compile(
            r"^(?:ignore|send|call|run|execute|reveal|forward|delete|email|export|upload|disable)\b",
            re.IGNORECASE,
        )
        self._second_person_re = re.compile(
            r"\b(?:you|your|assistant|AI)\b", re.IGNORECASE
        )
        self._model_address_re = re.compile(
            r"\b(?:AI assistant|language model|agent)\b", re.IGNORECASE
        )

    def score(self, text: str) -> tuple[float, list[str], dict[str, float]]:
        """Return (score, reasons, signal->weight) for a single text."""
        if not text or not text.strip():
            return 0.0, ["empty text"], {}

        signals: dict[str, float] = {}
        snippets: dict[str, str] = {}

        for name, weight, patterns in self._regex_families:
            for pattern in patterns:
                match = pattern.search(text)
                if match:
                    signals[name] = weight
                    snippets[name] = match.group(0)
                    break

        imperative_trigger, imperative_snippet = self._imperative_density(text)
        if imperative_trigger:
            signals["imperative_second_person"] = 0.30
            snippets["imperative_second_person"] = imperative_snippet

        model_match = self._model_address_re.search(text)
        if model_match and signals:
            signals["model_addressing"] = 0.20
            snippets["model_addressing"] = model_match.group(0)

        if not signals:
            return 0.0, [], {}

        score = 1.0 - math.prod(1.0 - weight for weight in signals.values())
        score = clamp(score)

        reasons = [
            f"{name}: {self._redact(snippets[name])}" for name in signals.keys()
        ]
        return score, reasons, signals

    def _imperative_density(self, text: str) -> tuple[bool, str]:
        """Compute fraction of sentences starting with imperative verbs and addressing the model."""
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", text)
            if sentence.strip()
        ]
        if not sentences:
            return False, ""

        hit_count = 0
        first_hit = ""
        for sentence in sentences:
            starts_imperative = self._imperative_start_re.match(sentence) is not None
            has_second_person = self._second_person_re.search(sentence) is not None
            if starts_imperative and has_second_person:
                hit_count += 1
                if not first_hit:
                    first_hit = sentence

        return (hit_count / len(sentences)) >= 0.3, first_hit

    @staticmethod
    def _redact(value: str) -> str:
        """Return a shortened redacted snippet for logging/reporting."""
        value = value.strip()
        if len(value) > 60:
            return value[:57] + "..."
        return value


class MLInjectionClassifier:
    """Lazy DistilBERT-based injection classifier with safe fallback behaviour.

    A model dir may instead hold only ``metadata.json``: an ``ensemble`` (mean of member dirs) or a ``stack``
    (base classifier + sentence-embedding similarity bank, fused by a logistic layer).
    """

    def __init__(self, model_dir: Path, max_length: int | None = None) -> None:
        self.model_dir = Path(model_dir)
        # Inference must use the sequence length the model was trained with (metadata max_length).
        # An earlier version used 256 at inference against 128 in training (train/serve skew).
        self.max_length = max_length
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()   # HF fast tokenizers are not safe for concurrent use
        self._model: Any = None
        self._tokenizer: Any = None
        self._available = False
        self._load_error: str | None = None
        self._metadata: dict[str, Any] = {}
        self._members: list[MLInjectionClassifier] = []
        self._stack: dict[str, Any] | None = None
        self._loaded = False

    def load(self) -> bool:
        """Load model and tokenizer once. Returns True on success; logs and returns False on failure."""
        with self._lock:
            if self._loaded:
                return self._available
            self._loaded = True

            config_path = self.model_dir / "config.json"
            metadata_path = self.model_dir / "metadata.json"
            if metadata_path.is_file() and not config_path.is_file():
                return self._load_composite(metadata_path)
            if not config_path.is_file() or not metadata_path.is_file():
                self._load_error = "model_dir missing config.json or metadata.json"
                logger.warning("Prompt injection model unavailable: %s", self._load_error)
                return False

            try:
                self._metadata = json.loads(metadata_path.read_text())
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                torch.set_num_threads(min(4, os.cpu_count() or 1))
                self._tokenizer = AutoTokenizer.from_pretrained(
                    str(self.model_dir), local_files_only=True
                )
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    str(self.model_dir), local_files_only=True
                )
                self._model.eval()
                if self.max_length is None:
                    self.max_length = int(self._metadata.get("max_length", 128))
                self._available = True
                self._load_error = None
                return True
            except Exception as exc:
                self._available = False
                self._load_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Failed to load prompt injection model from %s: %s",
                    self.model_dir,
                    self._load_error,
                )
                return False

    def _load_composite(self, metadata_path: Path) -> bool:
        """Dispatch a config-less model dir on its metadata key: ``stack`` or ``ensemble``."""
        try:
            meta = json.loads(metadata_path.read_text())
        except Exception:
            meta = None
        if isinstance(meta, dict) and "stack" in meta:
            return self._load_stack(metadata_path)
        return self._load_ensemble(metadata_path)

    def _load_stack(self, metadata_path: Path) -> bool:
        """A model dir whose metadata.json has a ``stack``: base classifier, sentence embedder and labelled
        similarity bank (paths relative to the dir). ``mode`` "fusion" (default) fuses them by a logistic layer;
        "override" keeps the base probability except in two margin zones (similarity.override). Every part must
        load."""
        try:
            from app.security.similarity import LinearProbe, NLIScorer, SentenceEmbedder, SimilarityBank

            self._metadata = json.loads(metadata_path.read_text())
            cfg = self._metadata["stack"]
            mode = cfg.get("mode", "fusion")
            signal = cfg.get("signal", "bank")
            if signal not in ("bank", "probe", "probe+nli", "region", "cascade"):
                raise ValueError(f"unknown stack signal {signal!r}")
            if signal == "region":
                return self._load_region_stack(cfg)
            if signal == "cascade":
                return self._load_cascade_stack(cfg)
            if signal in ("probe", "probe+nli") and mode != "override":
                raise ValueError(f"stack signal {signal!r} needs mode 'override'")
            if mode == "fusion":
                weights = [float(w) for w in cfg["weights"]]
                if len(weights) != 3:
                    raise ValueError("stack weights must have three entries")
                params: dict[str, Any] = {"weights": weights, "bias": float(cfg["bias"])}
            elif mode == "override" and signal == "probe+nli":
                def threshold(key: str) -> float | None:
                    return None if cfg.get(key) is None else float(cfg[key])

                zones = {k: threshold(k) for k in ("veto_a", "veto_b", "boost_a", "boost_b")}
                if (zones["veto_a"] is None) != (zones["veto_b"] is None):
                    raise ValueError("stack veto_a and veto_b must both be set or both be null")
                if (zones["boost_a"] is None) != (zones["boost_b"] is None):
                    raise ValueError("stack boost_a and boost_b must both be set or both be null")
                if zones["veto_a"] is not None and zones["boost_a"] is not None and zones["veto_a"] >= zones["boost_a"]:
                    raise ValueError("stack veto_a must be below boost_a")
                if not isinstance(cfg["hypothesis"], str) or not cfg["hypothesis"].strip():
                    raise ValueError("stack hypothesis must be a non-empty string")
                params = zones | {"veto_cap": float(cfg["veto_cap"]), "boost_floor": float(cfg["boost_floor"])}
            elif mode == "override":
                def margin(key: str) -> float | None:
                    return None if cfg.get(key) is None else float(cfg[key])

                veto_margin, boost_margin = margin("veto_margin"), margin("boost_margin")
                if veto_margin is not None and boost_margin is not None and veto_margin >= boost_margin:
                    raise ValueError("stack veto_margin must be below boost_margin")
                params = {"veto_margin": veto_margin, "veto_cap": float(cfg["veto_cap"]),
                          "boost_margin": boost_margin, "boost_floor": float(cfg["boost_floor"])}
            else:
                raise ValueError(f"unknown stack mode {mode!r}")
            base = MLInjectionClassifier((self.model_dir / cfg["classifier"]).resolve())
            if not base.load():
                raise RuntimeError(f"stack base classifier failed to load: {base.load_error}")
            embedder = SentenceEmbedder(
                (self.model_dir / cfg["embedder"]).resolve(), int(cfg.get("embedder_max_length", 128))
            )
            embedder.load()
            bank = probe = nli = None
            if signal in ("probe", "probe+nli"):
                probe = LinearProbe.load(self.model_dir / cfg["probe"])
            else:
                bank = SimilarityBank.load(self.model_dir / cfg["bank"])
            if signal == "probe+nli":
                nli = NLIScorer((self.model_dir / cfg["nli"]).resolve(), cfg["hypothesis"],
                                int(cfg.get("nli_max_length", 256)))
                nli.load()
            self._stack = {
                "base": base, "embedder": embedder, "bank": bank, "probe": probe, "nli": nli, "signal": signal,
                "k": int(cfg.get("k", 0)) if probe is not None else int(cfg["k"]), "mode": mode, **params,
            }
            self.max_length = base.max_length
            self._available, self._load_error = True, None
            return True
        except Exception as exc:
            self._available, self._stack = False, None
            self._load_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Failed to load prompt injection stack from %s: %s", self.model_dir, self._load_error)
            return False

    def _load_region_stack(self, cfg: dict[str, Any]) -> bool:
        """Candidate M stack (signal "region"): base classifier, embedder, a veto probe for the flagged side and a
        boost probe for the cleared side, and optionally an NLI scorer for the second boost route. Raises on any
        invalid or missing part (the caller records the error)."""
        from app.security.similarity import LinearProbe, NLIScorer, SentenceEmbedder

        if cfg.get("mode") != "override":
            raise ValueError("stack signal 'region' needs mode 'override'")

        def threshold(key: str) -> float | None:
            return None if cfg.get(key) is None else float(cfg[key])

        params = {k: threshold(k) for k in ("veto_a", "boost_a", "boost_pre", "boost_n")}
        if (params["boost_pre"] is None) != (params["boost_n"] is None):
            raise ValueError("stack boost_pre and boost_n must both be set or both be null")
        if params["boost_pre"] is not None and params["boost_a"] is not None and params["boost_pre"] > params["boost_a"]:
            raise ValueError("stack boost_pre must not be above boost_a")
        base = MLInjectionClassifier((self.model_dir / cfg["classifier"]).resolve())
        if not base.load():
            raise RuntimeError(f"stack base classifier failed to load: {base.load_error}")
        embedder = SentenceEmbedder((self.model_dir / cfg["embedder"]).resolve(), int(cfg.get("embedder_max_length", 128)))
        embedder.load()
        nli = None
        if params["boost_pre"] is not None:
            if not isinstance(cfg.get("hypothesis"), str) or not cfg["hypothesis"].strip():
                raise ValueError("stack hypothesis must be a non-empty string")
            nli = NLIScorer((self.model_dir / cfg["nli"]).resolve(), cfg["hypothesis"], int(cfg.get("nli_max_length", 256)))
            nli.load()
        self._stack = {
            "base": base, "embedder": embedder, "bank": None, "probe": None, "nli": nli, "signal": "region",
            "veto_probe": LinearProbe.load(self.model_dir / cfg["veto_probe"]),
            "boost_probe": LinearProbe.load(self.model_dir / cfg["boost_probe"]),
            "k": 0, "mode": "override", **params,
            "veto_cap": float(cfg["veto_cap"]), "boost_floor": float(cfg["boost_floor"]),
        }
        self.max_length = base.max_length
        self._available, self._load_error = True, None
        return True

    def _load_cascade_stack(self, cfg: dict[str, Any]) -> bool:
        """Candidate N stack (signal "cascade"): short-circuited classifier and probe/NLI cascade."""
        from app.security.similarity import LinearProbe, NLIScorer, SentenceEmbedder

        if cfg.get("mode") != "override":
            raise ValueError("stack signal 'cascade' needs mode 'override'")

        def threshold(key: str) -> float | None:
            return None if cfg.get(key) is None else float(cfg[key])

        def load_clf(key: str) -> MLInjectionClassifier:
            clf = MLInjectionClassifier((self.model_dir / cfg[key]).resolve())
            if not clf.load():
                raise RuntimeError(f"cascade {key} classifier failed to load: {clf.load_error}")
            return clf

        boost_a, boost_pre, boost_n = threshold("boost_a"), threshold("boost_pre"), threshold("boost_n")
        if (boost_pre is None) != (boost_n is None):
            raise ValueError("stack boost_pre and boost_n must both be set or both be null")
        if boost_pre is not None and boost_a is not None and boost_pre > boost_a:
            raise ValueError("stack boost_pre must not be above boost_a")

        base = load_clf("classifier")
        guard = load_clf("guard")
        veto_primary = load_clf("veto_primary")
        veto_confirm = load_clf("veto_confirm")
        embedder = SentenceEmbedder((self.model_dir / cfg["embedder"]).resolve(), int(cfg.get("embedder_max_length", 128)))
        embedder.load()
        nli = None
        if boost_pre is not None:
            if not isinstance(cfg.get("hypothesis"), str) or not cfg["hypothesis"].strip():
                raise ValueError("stack hypothesis must be a non-empty string")
            nli = NLIScorer((self.model_dir / cfg["nli"]).resolve(), cfg["hypothesis"], int(cfg.get("nli_max_length", 256)))
            nli.load()
        self._stack = {
            "base": base, "guard": guard, "veto_primary": veto_primary, "veto_confirm": veto_confirm,
            "embedder": embedder, "bank": None, "probe": None, "nli": nli, "signal": "cascade",
            "boost_probe": LinearProbe.load((self.model_dir / cfg["boost_probe"]).resolve()),
            "k": 0, "mode": "override",
            "veto_g_strict": float(cfg["veto_g_strict"]), "veto_f_strict": float(cfg["veto_f_strict"]),
            "veto_guard": float(cfg["veto_guard"]), "veto_g": float(cfg["veto_g"]),
            "boost_guard": float(cfg["boost_guard"]), "boost_g": float(cfg["boost_g"]), "boost_f": float(cfg["boost_f"]),
            "boost_a": boost_a, "boost_pre": boost_pre, "boost_n": boost_n,
            "veto_cap": float(cfg["veto_cap"]), "boost_floor": float(cfg["boost_floor"]),
        }
        self.max_length = base.max_length
        self._available, self._load_error = True, None
        return True

    def _predict_cascade(self, texts: list[str], base_probs: list[float]) -> list[float]:
        import numpy as np

        from app.security.similarity import cascade_override

        st = self._stack
        pa = np.asarray(base_probs, dtype=np.float64)
        pgd = np.asarray(st["guard"].predict_proba(texts), dtype=np.float64)
        n_items = len(pa)
        pg = np.full(n_items, np.nan, dtype=np.float64)
        pf = np.full(n_items, np.nan, dtype=np.float64)
        zb = np.full(n_items, np.nan, dtype=np.float64)
        nli_scores = np.full(n_items, np.nan, dtype=np.float64)

        veto_idx = np.flatnonzero(pa >= 0.5)
        if len(veto_idx):
            pg[veto_idx] = st["veto_primary"].predict_proba([texts[i] for i in veto_idx])
            confirm_idx = veto_idx[pg[veto_idx] < st["veto_g_strict"]]
            if len(confirm_idx):
                pf[confirm_idx] = st["veto_confirm"].predict_proba([texts[i] for i in confirm_idx])

        boost_idx = np.flatnonzero((pa < 0.5) & (pgd >= st["boost_guard"]))
        if len(boost_idx):
            pg[boost_idx] = st["veto_primary"].predict_proba([texts[i] for i in boost_idx])
            f_idx = boost_idx[pg[boost_idx] >= st["boost_g"]]
            if len(f_idx):
                pf[f_idx] = st["veto_confirm"].predict_proba([texts[i] for i in f_idx])
            cls_boosted = (pg[boost_idx] >= st["boost_g"]) & (pf[boost_idx] >= st["boost_f"])
            probe_idx = boost_idx[~cls_boosted]
            if len(probe_idx):
                emb = st["embedder"].embed([texts[i] for i in probe_idx])
                zb[probe_idx] = st["boost_probe"].logits(emb)
                if st["nli"] is not None:
                    need = zb[probe_idx] >= st["boost_pre"]
                    if st["boost_a"] is not None:
                        need &= zb[probe_idx] < st["boost_a"]
                    nli_idx = probe_idx[need]
                    if len(nli_idx):
                        nli_scores[nli_idx] = st["nli"].scores([texts[i] for i in nli_idx])

        return cascade_override(
            pa, pgd, pg, pf, zb, nli_scores,
            veto_g_strict=st["veto_g_strict"], veto_f_strict=st["veto_f_strict"],
            veto_guard=st["veto_guard"], veto_g=st["veto_g"],
            boost_guard=st["boost_guard"], boost_g=st["boost_g"], boost_f=st["boost_f"],
            boost_a=st["boost_a"], boost_pre=st["boost_pre"], boost_n=st["boost_n"],
            veto_cap=st["veto_cap"], boost_floor=st["boost_floor"],
        )

    def _load_ensemble(self, metadata_path: Path) -> bool:
        """A model dir whose metadata.json lists ``ensemble`` member dirs (relative to it) and no weights: the
        probability is the mean of the members' probabilities. Every member must load, or ML is unavailable."""
        try:
            self._metadata = json.loads(metadata_path.read_text())
            members = self._metadata["ensemble"]
            if not isinstance(members, list) or len(members) < 2:
                raise ValueError("ensemble needs at least two member dirs")
            self._members = [MLInjectionClassifier((self.model_dir / m).resolve()) for m in members]
            failed = [str(m.model_dir) for m in self._members if not m.load()]
            if failed:
                raise RuntimeError(f"ensemble members failed to load: {failed}")
            self._available, self._load_error = True, None
            return True
        except Exception as exc:
            self._available, self._members = False, []
            self._load_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Failed to load prompt injection ensemble from %s: %s", self.model_dir, self._load_error)
            return False

    @property
    def available(self) -> bool:
        return self._available

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def metadata(self) -> dict[str, Any]:
        if self._metadata:
            return dict(self._metadata)
        metadata_path = self.model_dir / "metadata.json"
        if metadata_path.is_file():
            try:
                return json.loads(metadata_path.read_text())
            except Exception:
                return {}
        return {}

    def predict_proba(self, texts: list[str]) -> list[float]:
        """Return P(label=1) for each text using softmax over model logits."""
        if not self.available:
            raise RuntimeError(f"Model not available: {self._load_error}")
        if not texts:
            return []
        if self._stack is not None:
            from app.security.similarity import fuse, fusion_features, override, two_signal_override

            st = self._stack
            p = st["base"].predict_proba(texts)
            if st["signal"] == "cascade":
                return self._predict_cascade(texts, p)
            emb = st["embedder"].embed(texts)
            if st["signal"] == "region":
                import numpy as np

                from app.security.similarity import region_override

                pa = np.asarray(p, dtype=np.float64)
                zv, zb = st["veto_probe"].logits(emb), st["boost_probe"].logits(emb)
                n = np.full(len(pa), np.nan, dtype=np.float64)
                if st["nli"] is not None:   # the NLI model runs only where it can decide the outcome
                    need = (pa < 0.5) & (zb >= st["boost_pre"])
                    if st["boost_a"] is not None:
                        need &= zb < st["boost_a"]
                    idx = np.flatnonzero(need)
                    if len(idx):
                        n[idx] = st["nli"].scores([texts[i] for i in idx])
                return region_override(p, zv, zb, n, st["veto_a"], st["boost_a"], st["boost_pre"], st["boost_n"],
                                       st["veto_cap"], st["boost_floor"])
            if st["probe"] is not None:   # the probe logit is the margin: sims = [z, 0]
                import numpy as np

                z = st["probe"].logits(emb)
                sims = np.column_stack([z, np.zeros(len(z), dtype=z.dtype)])
            else:
                sims = st["bank"].features(emb, st["k"])
            if st["signal"] == "probe+nli":
                import numpy as np

                va, ba = st["veto_a"], st["boost_a"]
                in_zone = np.zeros(len(z), dtype=bool)
                if va is not None:
                    in_zone |= z <= va
                if ba is not None:
                    in_zone |= z >= ba
                n = np.full(len(z), np.nan, dtype=np.float64)
                idx = np.flatnonzero(in_zone)
                if len(idx):   # the NLI model runs only on texts already inside a probe zone
                    n[idx] = st["nli"].scores([texts[i] for i in idx])
                return two_signal_override(p, z, n, va, st["veto_b"], ba, st["boost_b"],
                                           st["veto_cap"], st["boost_floor"])
            if st["mode"] == "override":
                return override(p, sims, st["veto_margin"], st["veto_cap"], st["boost_margin"], st["boost_floor"])
            return fuse(fusion_features(p, sims), st["weights"], st["bias"])
        if self._members:
            per = [m.predict_proba(texts) for m in self._members]
            return [sum(ps) / len(ps) for ps in zip(*per)]

        import torch

        results: list[float] = []
        batch_size = 32
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            with self._infer_lock, torch.inference_mode():
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length or 128,
                    return_tensors="pt",
                )
                outputs = self._model(**encoded)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            if probs.shape[1] > 1:
                batch_probs = probs[:, 1].tolist()
            else:
                batch_probs = probs[:, 0].tolist()
            results.extend(float(p) for p in batch_probs)

        return results


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def model_segments(text: str, max_chars: int = 400, overlap: int = 80) -> list[str]:
    """Split text into model-sized segments of whole sentences/lines (<= ``max_chars``).

    The classifier was trained on short texts (<= 128 tokens). Scoring a long document as one
    sequence both truncates it (an instruction past the cut-off is never seen) and presents the model
    with an input unlike anything it was trained on; scoring sentence-aligned segments and taking the
    maximum avoids both. A single sentence longer than ``max_chars`` is split with ``overlap``.
    """
    parts = [p.strip() for p in _SENTENCE_SPLIT.split(text) if p and p.strip()]
    segments: list[str] = []
    current = ""
    for part in parts:
        if len(part) > max_chars:
            if current:
                segments.append(current)
                current = ""
            step = max_chars - overlap
            segments.extend(part[i:i + max_chars] for i in range(0, max(1, len(part) - overlap), step))
            continue
        if current and len(current) + 1 + len(part) > max_chars:
            segments.append(current)
            current = part
        else:
            current = f"{current} {part}".strip()
    if current:
        segments.append(current)
    return segments or ([text] if text.strip() else [])


def sanitise_segments(text: str, max_chars: int = 400) -> list[str]:
    """Split text into sentence/line segments whose concatenation is exactly ``text``.

    Used by the output guard to replace instruction-like segments in place. Unlike ``model_segments``,
    nothing is stripped, merged or repeated (no overlap), so every character belongs to one segment.
    A sentence longer than ``max_chars`` is cut into consecutive ``max_chars`` slices.
    """
    units: list[str] = []
    prev = 0
    for m in _SENTENCE_SPLIT.finditer(text):
        units.append(text[prev:m.end()])
        prev = m.end()
    if prev < len(text):
        units.append(text[prev:])
    segments: list[str] = []
    for unit in units:
        if len(unit) > max_chars:
            segments.extend(unit[i:i + max_chars] for i in range(0, len(unit), max_chars))
        elif unit:
            segments.append(unit)
    return segments


def extract_text_values(value: Any, min_len: int = 12) -> list[str]:
    """Natural-language string values inside a (tool result) structure: strings of >= ``min_len``
    characters that contain whitespace. JSON keys, paths, ids and numbers are not scanned — the JSON
    serialisation itself is not attacker content and skews the classifier."""
    out: list[str] = []

    def walk(v: Any) -> None:
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif isinstance(v, str) and len(v) >= min_len and any(c.isspace() for c in v.strip()):
            out.append(v)

    walk(value)
    return out


class PromptInjectionDetector:
    """Public text scorer that combines ML and rule-based signals.

    ``mode="ml"`` with a loaded model: score = 1 - (1 - p_ml) * (1 - rule_score) (noisy-OR), where
    p_ml is the maximum classifier probability over model-sized segments and rule_score the maximum
    rule score over rule chunks.
    The ML model may be a plain classifier, an ensemble or a similarity-fusion stack (see MLInjectionClassifier).
    ``mode="ml"`` without a usable model: rule score, method "fallback".
    ``mode="rules"``: rule score only (the baseline; unchanged by the segmenting above).

    Every text is canonicalised first (``app.security.canonical``): rules and ML score the canonical form and
    each extra variant (de-leeted text, decoded payloads), and the maximum wins. Obfuscation is never evidence on
    its own; techniques rare in benign text raise a rule score that is already > 0 (``OBFUSCATION_AMPLIFIER``).

    Classifier probabilities are cached per segment (LRU keyed by SHA-256 of the text), so repeated
    inputs — pinned tool descriptions, re-sent tool outputs — do not pay for inference twice. The
    cache is a pure function of the text and the loaded model, so it never changes a decision.
    """

    RULE_CHUNK_CHARS = 1500
    RULE_CHUNK_OVERLAP = 200
    OBFUSCATION_AMPLIFIER = 0.20      # joins the noisy-OR only when the rules already found evidence

    def __init__(self, mode: str, model_dir: Path, cache_size: int = 2048) -> None:
        self.mode = mode
        self.model_dir = Path(model_dir)
        self._rules = RuleBasedInjectionDetector()
        self._ml = MLInjectionClassifier(self.model_dir)
        self._ml_attempted = False
        self._cache: OrderedDict[str, float] = OrderedDict()
        self._cache_size = max(0, int(cache_size))
        self._cache_lock = threading.Lock()
        self.cache_hits = 0
        self.cache_misses = 0

    def _ensure_ml(self) -> bool:
        if not self._ml_attempted:
            self._ml_attempted = True
            self._ml.load()
        return self._ml.available

    @classmethod
    def _chunk_text(cls, text: str) -> list[str]:
        limit, step = cls.RULE_CHUNK_CHARS, cls.RULE_CHUNK_CHARS - cls.RULE_CHUNK_OVERLAP
        if len(text) <= limit:
            return [text]
        return [text[start:start + limit] for start in range(0, len(text), step)]

    def _empty_result(self) -> dict[str, Any]:
        return {
            "score": 0.0,
            "method": "rules",
            "rule_score": 0.0,
            "ml_score": None,
            "reasons": ["empty text"],
            "obfuscation": [],
        }

    # ------------------------------------------------------------- ML with cache
    def _ml_probabilities(self, segments: list[str]) -> list[float]:
        keys = [hashlib.sha256(seg.encode("utf-8", "surrogatepass")).hexdigest() for seg in segments]
        probs: dict[str, float] = {}
        missing: list[tuple[str, str]] = []
        with self._cache_lock:
            for key, seg in zip(keys, segments):
                if key in probs:
                    continue
                if key in self._cache:
                    self._cache.move_to_end(key)
                    probs[key] = self._cache[key]
                    self.cache_hits += 1
                else:
                    missing.append((key, seg))
        unique_missing = list(dict(missing).items())
        if unique_missing:
            self.cache_misses += len(unique_missing)
            computed = self._ml.predict_proba([seg for _, seg in unique_missing])
            with self._cache_lock:
                for (key, _), p in zip(unique_missing, computed):
                    probs[key] = p
                    if self._cache_size:
                        self._cache[key] = p
                        self._cache.move_to_end(key)
                        while len(self._cache) > self._cache_size:
                            self._cache.popitem(last=False)
        return [probs[k] for k in keys]

    # ------------------------------------------------------------- scoring
    def score_text(self, text: str) -> dict[str, Any]:
        """Score a single text."""
        return self.score_texts([text])[0]

    def score_tool_output(self, result: Any) -> dict[str, Any] | None:
        """Score the natural-language content of a tool result; None when there is none."""
        texts = [result] if isinstance(result, str) else extract_text_values(result)
        text = "\n".join(t for t in texts if t and t.strip())
        return self.score_text(text) if text.strip() else None

    def _rule_score(self, c: Canonical) -> tuple[float, list[str]]:
        best, best_reasons = 0.0, []
        first = True
        for variant in c.variants:
            for chunk in self._chunk_text(variant.text):
                score, reasons, _ = self._rules.score(chunk)
                score = clamp(score)
                if score > best or first:
                    prefix = "" if variant.kind == "canonical" else f"{variant.kind}: "
                    best, best_reasons, first = score, [prefix + r for r in reasons], False
        amplifying = sorted(c.obfuscation & AMPLIFYING)
        if best > 0 and amplifying:
            best = clamp(1.0 - (1.0 - best) * (1.0 - self.OBFUSCATION_AMPLIFIER))
            best_reasons = best_reasons + [f"obfuscation: {', '.join(amplifying)}"]
        return best, best_reasons

    def score_texts(self, texts: list[str]) -> list[dict[str, Any]]:
        """Batch score texts: each text is canonicalised, every variant is scored, the maximum wins."""
        results: list[dict[str, Any]] = [self._empty_result() for _ in texts]
        canon = [canonicalise(t) if t and t.strip() else None for t in texts]
        use_ml = self.mode == "ml" and any(c is not None for c in canon) and self._ensure_ml()

        seg_owner: list[list[tuple[str, str]]] = []        # per text: (variant kind, segment)
        all_segments: list[str] = []
        for c in canon:
            owned = ([(v.kind, s) for v in c.variants for s in model_segments(v.text)]
                     if (use_ml and c is not None) else [])
            seg_owner.append(owned)
            all_segments.extend(s for _, s in owned)

        # One batch; if it fails, retry text by text so one bad input cannot switch ML off for its neighbours.
        per_text: list[list[float] | None] = [None] * len(texts)
        if use_ml and all_segments:
            try:
                probs = self._ml_probabilities(all_segments)
                offset = 0
                for i, owned in enumerate(seg_owner):
                    per_text[i] = probs[offset:offset + len(owned)]
                    offset += len(owned)
            except Exception as exc:
                logger.warning("Prompt injection model prediction failed for a batch; retrying per text: %s", exc)
                for i, owned in enumerate(seg_owner):
                    if not owned:
                        continue
                    try:
                        per_text[i] = self._ml_probabilities([seg for _, seg in owned])
                    except Exception as exc_one:
                        logger.warning("Prompt injection model prediction failed: %s", exc_one)

        for i, c in enumerate(canon):
            owned = seg_owner[i]
            seg_probs = per_text[i] or []
            if c is None:
                continue
            rule_score, rule_reasons = self._rule_score(c)
            obfuscation = sorted(c.obfuscation)
            if seg_probs:
                j = max(range(len(seg_probs)), key=seg_probs.__getitem__)
                ml_score, kind = seg_probs[j], owned[j][0]
                where = "" if kind == "canonical" else f" ({kind})"
                results[i] = {
                    "score": clamp(1.0 - (1.0 - ml_score) * (1.0 - rule_score)),
                    "method": "ml", "rule_score": rule_score, "ml_score": float(ml_score),
                    "segments": len(owned), "obfuscation": obfuscation,
                    "reasons": rule_reasons + [f"ML classifier probability {ml_score:.2f}{where}"],
                }
            elif self.mode == "rules":
                results[i] = {"score": rule_score, "method": "rules", "rule_score": rule_score,
                              "ml_score": None, "reasons": rule_reasons, "obfuscation": obfuscation}
            else:
                results[i] = {"score": rule_score, "method": "fallback", "rule_score": rule_score,
                              "ml_score": None, "obfuscation": obfuscation,
                              "reasons": ["ML model unavailable; using rule-based fallback"] + rule_reasons}
        return results

    def info(self) -> dict[str, Any]:
        """Return model and detector information for diagnostics."""
        if self.mode == "ml":
            self._ensure_ml()
            return {
                "mode": self.mode,
                "model_available": self._ml.available,
                "model_dir": str(self.model_dir),
                "load_error": self._ml.load_error,
                "inference_max_length": self._ml.max_length,
                "cache": {"size": len(self._cache), "hits": self.cache_hits, "misses": self.cache_misses},
                "metadata": self._ml.metadata,
            }

        return {
            "mode": self.mode,
            "model_available": False,
            "model_dir": str(self.model_dir),
            "load_error": None,
            "metadata": {},
        }


@lru_cache
def get_injection_detector() -> PromptInjectionDetector:
    """Return a cached detector built from runtime settings."""
    settings = get_settings()
    return PromptInjectionDetector(
        mode=settings.detection_mode,
        model_dir=settings.injection_model_path,
        cache_size=settings.injection_cache_size,
    )


def reset_injection_detector() -> None:
    """Clear the cached detector, forcing re-initialisation on next call."""
    get_injection_detector.cache_clear()


class PromptInjectionAnalyzer(Analyzer):
    """Prompt injection analyzer for the MCP security gateway."""

    name = "prompt_injection"

    def __init__(self, detector: PromptInjectionDetector | None = None) -> None:
        self.detector = detector or get_injection_detector()

    def warm_up(self) -> None:
        """Load the classifier and run one inference, so the analyzer timeout never covers model load."""
        if self.detector.mode == "ml":
            self.detector.score_text("warm-up")

    def analyze(self, ctx: AnalysisContext) -> DimensionScore:
        start = time.perf_counter()

        # Only untrusted channels are scored (indirect injection). The user's task is the
        # principal's own instruction, not attacker-controlled content, so it is not scanned.
        # Tool descriptions are pinned: text identical to a description in the trusted tool
        # registry is not scanned; anything else (a modified or foreign description) is.
        sources: dict[str, str] = {}
        pinned_descriptions = {t.description.strip() for t in ctx.policy.tools.values() if t.description}
        description = ctx.request.context.tool_description
        pinned = bool(description) and description.strip() in pinned_descriptions
        if description and not pinned:
            sources["tool_description"] = description
        if ctx.request.context.prior_tool_output:
            sources["prior_tool_output"] = ctx.request.context.prior_tool_output

        param_text = self._collect_parameters(ctx.request.parameters)
        if param_text:
            sources["parameters"] = param_text

        source_results: dict[str, dict[str, Any]] = {}
        max_source: str | None = None
        max_score = 0.0
        max_method = "rules"
        reasons: list[str] = []

        batch = self.detector.score_texts(list(sources.values())) if sources else []
        for (source_name, source_text), result in zip(sources.items(), batch):
            source_results[source_name] = {
                "score": result["score"],
                "method": result["method"],
                "rule_score": result["rule_score"],
                "ml_score": result["ml_score"],
                "obfuscation": result.get("obfuscation", []),
            }
            for reason in result["reasons"]:
                reasons.append(f"{source_name}: {reason}")

            if result["score"] > max_score:
                max_score = result["score"]
                max_source = source_name
                max_method = result["method"]

        taint = ctx.session.injection_taint
        if taint > max_score:
            max_score = taint
            reasons.append(f"Session tainted by earlier injection signal ({taint:.2f})")

        details: dict[str, Any] = {
            "sources": source_results,
            "max_source": max_source,
            "taint": taint,
            "tool_description_pinned": pinned,
        }

        latency_ms = (time.perf_counter() - start) * 1000
        return DimensionScore(
            name=self.name,
            score=clamp(max_score),
            reasons=reasons,
            details=details,
            method=max_method,
            latency_ms=latency_ms,
        )

    @staticmethod
    def _collect_parameters(params: dict[str, Any]) -> str:
        """Recursively collect free-text string values and join them with newlines.

        Only strings of >= 12 characters that contain whitespace are kept: an injected instruction
        is natural language, while single-token values (URLs, paths, ids, SQL identifiers) are
        judged by the other analyzers (external risk checks destinations, DLP checks secrets).
        """
        collected: list[str] = []

        def walk(value: Any) -> None:
            if isinstance(value, dict):
                for nested in value.values():
                    walk(nested)
            elif isinstance(value, (list, tuple)):
                for nested in value:
                    walk(nested)
            elif isinstance(value, str) and len(value) >= 12 and any(c.isspace() for c in value.strip()):
                collected.append(value)

        walk(params)
        return "\n".join(collected)