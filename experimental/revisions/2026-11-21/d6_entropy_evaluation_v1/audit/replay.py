"""Primary verified scorer and independent NumPy replay of saved CPU arrays."""
import hashlib
import math
from pathlib import Path

import numpy as np

GRID = (0.30, 0.40, 0.50, 0.60, 0.70)
WIDTHS = {"fashion": 142, "mmimdb": 23, "n24news": 24}
TASK_METRICS_SHA256 = "e94c4b0e837fef4121cdaa13d44420c2f3c1d6fdd0082fa34853cac9d3a5186b"
EPS = 1e-15
METRIC_ATOL = 2e-13
BRANCH_TOL = (5e-13, 5e-13)  # absolute, relative
MIXTURE_TOL = (2e-10, 2e-12)
LOGIT_TOL = (2e-8, 2e-10)
FIELDS = ("image_calibrated_logits", "text_calibrated_logits", "image_probabilities",
          "text_probabilities", "image_reliability", "text_reliability",
          "weights", "fused_probabilities", "logits", "decision_probabilities")
OPTIONAL = {"image_calibrated_logits", "text_calibrated_logits", "decision_probabilities"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def primary_score(arrays, *, dataset, split, primary_labels, threshold=None):
    """Apply the verified source metric and threshold routines to reconstructed logits."""
    from robust_mm.evaluation import task_metrics as src

    require(hashlib.sha256(Path(src.__file__).read_bytes()).hexdigest() == TASK_METRICS_SHA256,
            "wrong task-metric source bytes")
    require(split in ("validation", "test") and dataset in WIDTHS, "unknown scoring context")
    logits, targets = np.asarray(arrays["logits"]), np.asarray(arrays["targets"])
    kwargs = dict(sample_ids=list(arrays["ids"]), split=split)
    trace = []
    if dataset == "mmimdb":
        identity = src.MMIMDB_MODELING_LABEL_SPACE_IDENTITY
        if split == "validation":
            require(threshold is None, "validation threshold must be selected")
            selected = src.select_global_multilabel_threshold(
                targets, logits, GRID, split=split, label_space_identity=identity)
            threshold = selected.threshold
            trace = [dict(threshold=x.threshold, macro_f1=x.macro_f1, micro_f1=x.micro_f1)
                     for x in selected.validation_trace]
        require(threshold in GRID, "missing or invalid frozen MM-IMDb threshold")
        result = src.evaluate_mmimdb(logits, targets, threshold=threshold,
                                     label_space_identity=identity, **kwargs)
    else:
        require(threshold is None, "unexpected threshold for argmax")
        score = src.evaluate_fashion if dataset == "fashion" else src.evaluate_n24news
        result = score(logits, targets, **kwargs)
    require(tuple(result.primary_label_indices) == tuple(primary_labels), "primary class order")
    predictions = np.array([row.prediction for row in result.per_sample],
                           dtype=np.int8 if dataset == "mmimdb" else np.int64)
    return predictions, dict(result.metrics), threshold, trace


def _link(logits, multilabel):
    if not multilabel:
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)
    # Common scorer evaluates the negative half without positive exponent overflow.
    z = np.exp(-np.abs(logits))
    return np.where(logits >= 0, 1.0 / (1.0 + z), z / (1.0 + z))


def _reconstruct(probabilities, multilabel):
    if not multilabel:
        return np.log(np.maximum(probabilities, EPS))
    safe = np.clip(probabilities, EPS, 1 - EPS)
    return np.log(safe) - np.log1p(-safe)


def formula(image_logits, text_logits, mask, image_temperature, text_temperature, dataset):
    image_logits, text_logits, mask = map(np.asarray, (image_logits, text_logits, mask))
    require(image_logits.shape == text_logits.shape and image_logits.ndim == 2
            and image_logits.shape[1] == WIDTHS[dataset] and len(image_logits), "raw logit shape")
    require(mask.shape == (len(image_logits), 2) and mask.dtype == np.bool_
            and mask.any(axis=1).all(), "invalid/all-missing mask")
    multilabel = dataset == "mmimdb"
    result = {}
    for index, (name, raw, temp) in enumerate((
            ("image", image_logits, image_temperature), ("text", text_logits, text_temperature))):
        require(raw.dtype == np.float32 and np.isfinite(raw).all(), "invalid raw branch logits")
        require(np.isfinite(temp) and temp > 0, "temperature must be finite and positive")
        calibrated = raw.astype(np.float64) / temp
        require(np.isfinite(calibrated).all(), "nonfinite calibrated logits")
        probs = _link(calibrated, multilabel)
        if multilabel:
            safe = np.clip(probs, EPS, 1 - EPS)
            complement = 1.0 - safe
            entropy = -(safe * np.log(safe) + complement * np.log(complement))
            reliability = 1.0 - entropy.mean(axis=1) / math.log(2.0)
        else:
            entropy = -(probs * np.log(np.maximum(EPS, probs))).sum(axis=1)
            reliability = 1.0 - entropy / math.log(raw.shape[1])
        available = mask[:, index]
        result[name + "_reliability"] = np.where(available, np.clip(reliability, 0, 1), 0)
        result[name + "_probabilities"] = np.where(available[:, None], probs, 0)
        result[name + "_calibrated_logits"] = np.where(available[:, None], calibrated, 0)
    rel = np.column_stack((result["image_reliability"], result["text_reliability"]))
    total = rel.sum(axis=1, keepdims=True)
    weights = mask / mask.sum(axis=1, keepdims=True)
    np.divide(rel, total, out=weights, where=total > 1e-12)
    result["weights"] = weights
    mixture = (weights[:, :1] * result["image_probabilities"]
               + weights[:, 1:] * result["text_probabilities"])
    result["fused_probabilities"] = mixture
    result["logits"] = _reconstruct(mixture, multilabel)
    result["decision_probabilities"] = _link(result["logits"], multilabel)
    return result


def _close(key, actual, expected, *, extra=0.0):
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape and actual.dtype == np.float64
            and np.isfinite(actual).all() and np.isfinite(expected).all(), "shape/dtype/finite: " + key)
    tolerance = (LOGIT_TOL if key == "logits" else MIXTURE_TOL
                 if key in ("weights", "fused_probabilities", "decision_probabilities") else BRANCH_TOL)
    error = np.abs(actual - expected)
    require(np.all(error <= tolerance[0] + tolerance[1] * np.abs(expected) + extra),
            f"floating comparison failed: {key} maximum absolute difference {error.max()}")
    return float(error.max())


def _ratio(numer, denom):
    numer, denom = np.atleast_1d(numer), np.atleast_1d(denom)
    return np.divide(numer, denom, out=np.zeros(numer.shape), where=denom > 0)


def _multilabel_f1(y, pred):
    twice_tp = 2 * (y & pred).sum(axis=0)
    denom = y.sum(axis=0) + pred.sum(axis=0)
    return float(_ratio(twice_tp, denom).mean()), float(_ratio(twice_tp.sum(), denom.sum())[0])


def _average_precision(y, scores):
    """Threshold-grouped non-interpolated AP with zero for absent positives."""
    if not y.any():
        return 0.0
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    end = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), len(y) - 1]
    tp = np.cumsum(y[order])[end]
    return float(np.dot(np.diff(np.r_[0, tp]), tp / (end + 1)) / tp[-1])


def _numbers_match(actual, expected, name):
    require(set(actual) == set(expected), "metric field mismatch: " + name)
    for key, value in expected.items():
        require(math.isclose(actual[key], value, rel_tol=0, abs_tol=METRIC_ATOL),
                f"{name} mismatch for {key}: {actual[key]} / {value}")


def _audit_score(arrays, reference, dataset, split, labels, threshold, primary_trace):
    y = np.asarray(arrays["targets"])
    logits = reference["logits"]
    actual = np.asarray(arrays["predictions"])
    stored_logits = np.asarray(arrays["logits"])
    trace = []
    if dataset == "mmimdb":
        require(y.shape == logits.shape and np.isin(y, (0, 1)).all(), "multilabel targets")
        require(tuple(labels) == tuple(range(23)), "MM-IMDb modeling order")
        y = y.astype(bool)
        prob = reference["decision_probabilities"]
        stored_prob = _link(stored_logits, True)
        require(threshold in GRID, "threshold outside frozen grid")
        if "decision_probabilities" in arrays:
            saved = np.asarray(arrays["decision_probabilities"])
            candidates = GRID if split == "validation" else (threshold,)
            require(all(np.array_equal(saved >= t, stored_prob >= t) for t in candidates),
                    "saved decision-probability threshold decisions differ")
        if split == "validation":
            for candidate in GRID:
                decisions = prob >= candidate
                require(np.array_equal(decisions, stored_prob >= candidate), "grid decision mismatch")
                macro, micro = _multilabel_f1(y, decisions)
                trace.append(dict(threshold=candidate, macro_f1=macro, micro_f1=micro))
            require(len(primary_trace) == len(GRID), "missing primary trace")
            for saved, replayed in zip(primary_trace, trace):
                require(saved["threshold"] == replayed["threshold"], "threshold grid/order")
                _numbers_match(saved, replayed, "threshold trace")
            require(max(trace, key=lambda row: row["macro_f1"])["threshold"] == threshold,
                    "first exact maximum differs from selected threshold")
        pred = prob >= threshold
        require(np.array_equal(pred, stored_prob >= threshold), "reconstructed threshold decision")
        macro, micro = _multilabel_f1(y, pred)
        ap = [_average_precision(y[:, j], prob[:, j]) for j in range(23)]
        metrics = dict(macro_f1_primary=macro, micro_f1=micro, map_auprc=float(np.mean(ap)))
    else:
        require(threshold is None, "multiclass threshold")
        width = WIDTHS[dataset]
        require(y.shape == (len(logits),) and y.dtype.kind in "iu"
                and ((y >= 0) & (y < width)).all(), "multiclass targets")
        require(len(labels) and all(0 <= j < width for j in labels)
                and len(set(labels)) == len(labels), "invalid class indices")
        pred = np.argmax(logits, axis=1)
        require(np.array_equal(pred, np.argmax(stored_logits, axis=1)), "argmax mismatch")
        support = np.bincount(y, minlength=width)
        if dataset == "fashion":
            require(np.array_equal(labels, np.flatnonzero(support)), "frozen support vs targets")
        else:
            require(tuple(labels) == tuple(range(24)), "N24News class order")
        denom = support + np.bincount(pred, minlength=width)
        f1 = _ratio(2 * np.bincount(y[y == pred], minlength=width), denom)
        metrics = dict(macro_f1_primary=float(f1[list(labels)].mean()), accuracy=float((pred == y).mean()))
        if dataset == "fashion":
            metrics["macro_f1_fixed_142"] = float(f1.mean())
    require(np.array_equal(actual, pred), "published predictions differ")
    return metrics, trace


def audit_cell(arrays, *, dataset, split, image_temperature, text_temperature, ids, targets,
               mask, primary_labels, threshold=None, primary_metrics=None, source_outputs=None,
               primary_trace=()):
    """Audit a reopened saved cell against external membership and split-specific authority."""
    require(dataset in WIDTHS and split in ("validation", "test"), "unknown replay context")
    saved_ids = list(arrays["ids"])
    require(saved_ids == list(ids) and len(set(saved_ids)) == len(saved_ids)
            and all(isinstance(s, str) and s for s in saved_ids), "ordered ID mismatch")
    require(np.array_equal(arrays["targets"], targets), "ordered target mismatch")
    require(np.array_equal(arrays["availability_mask"], mask), "ordered mask mismatch")
    require(len(saved_ids) == len(targets) == len(mask), "membership count mismatch")
    ref = formula(arrays["image_logits"], arrays["text_logits"], arrays["availability_mask"],
                  image_temperature, text_temperature, dataset)
    require(len(ref["logits"]) == len(saved_ids), "branch count mismatch")
    errors = {}
    for key in FIELDS:
        if key not in arrays and key in OPTIONAL:
            continue
        extra = 0.0
        if key == "logits" and dataset == "mmimdb":
            # Up to eight binary64 machine epsilons in p at the positive end of a sigmoid
            # can be magnified by log-odds. Bound with the actual clamped transform at p±8eps;
            # independently require ordinary logit tolerance from the *saved* mixture below.
            p = ref["fused_probabilities"]
            delta = 8 * np.finfo(np.float64).eps
            upper = _reconstruct(np.minimum(1, p + delta), True)
            lower = _reconstruct(np.maximum(0, p - delta), True)
            extra = np.where(p > 0.9, np.maximum(upper - ref[key], ref[key] - lower), 0)
        errors[key] = _close(key, arrays[key], ref[key], extra=extra)
    _close("logits", arrays["logits"], _reconstruct(np.asarray(arrays["fused_probabilities"]),
                                                   dataset == "mmimdb"))
    source_errors = {}
    if split == "validation":
        require(source_outputs is not None, "separate verified-source validation replay required")
        for key in FIELDS:
            if key == "decision_probabilities" or key in OPTIONAL and key not in arrays:
                continue
            source_errors[key] = _close(key, arrays[key], source_outputs[key])
        common = _link(np.asarray(source_outputs["logits"]), dataset == "mmimdb")
        if dataset == "mmimdb":
            primary = _link(np.asarray(arrays["logits"]), True)
            require(all(np.array_equal(common >= t, primary >= t) for t in GRID),
                    "verified source grid decisions differ")
        else:
            require(np.array_equal(np.argmax(np.asarray(source_outputs["logits"]), axis=1),
                                   np.asarray(arrays["predictions"])), "verified source argmax differs")
    if dataset != "mmimdb" or split != "validation":
        require(not primary_trace, "unexpected threshold selection")
    metrics, trace = _audit_score(arrays, ref, dataset, split, tuple(primary_labels),
                                  threshold, primary_trace)
    require(primary_metrics is not None, "missing primary metric record")
    _numbers_match(primary_metrics, metrics, "primary metrics")
    return dict(status="PASS", dataset=dataset, split=split, examples=len(saved_ids), primary_labels=len(primary_labels),
                threshold=threshold, grid_trace=trace, metrics=metrics, formula_max_abs_errors=errors,
                source_max_abs_errors=source_errors, exact_decision_match=True)
