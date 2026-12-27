"""Tie-aware ranking metrics, plus regression on observed discounted costs."""

import numpy as np
from scipy.stats import rankdata


def summarize(target, prediction, trajectory):
    target, prediction = np.asarray(target), np.asarray(prediction)
    positive = target > 0
    count = int(positive.sum())
    negative = len(target) - count
    if not count or not negative:
        raise ValueError("Collision ranking requires observed positive and negative examples")
    ranks = rankdata(prediction, method="average")
    auc = (ranks[positive].sum() - count * (count + 1) / 2) / (count * negative)
    order = np.argsort(-prediction, kind="stable")
    scores, labels = prediction[order], positive[order]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    tp = np.cumsum(labels)[ends]
    recall = tp / count
    precision = tp / (ends + 1)
    ap = np.sum(np.diff(np.r_[0.0, recall]) * precision)
    error = np.square(prediction - target)
    return dict(
        rows=len(target),
        positive_rows=count,
        positive_trajectories=len(np.unique(np.asarray(trajectory)[positive])),
        AUROC=float(auc),
        average_precision=float(ap),
        prevalence=float(positive.mean()),
        AP_over_prevalence=float(ap / positive.mean()),
        MSE=float(error.mean()),
        positive_MSE=float(error[positive].mean()),
        negative_MSE=float(error[~positive].mean()),
        balanced_MSE=float((error[positive].mean() + error[~positive].mean()) * 0.5),
        predicted_mean=float(prediction.mean()),
        target_mean=float(target.mean()),
        negative_max=float(prediction[~positive].max()),
        positive_mean=float(prediction[positive].mean()),
    )
