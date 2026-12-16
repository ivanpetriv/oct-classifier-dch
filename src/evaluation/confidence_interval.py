from rich.progress import track

import numpy as np
import numpy.typing as npt
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def calculate_bootstrap_cis(
    y_true: npt.ArrayLike,
    y_pred: npt.ArrayLike,
    *,
    groups: npt.ArrayLike | None = None,
    n_bootstraps: int = 1000,
    ci_level: float = 0.95,
    random_state: int | None = 42,
) -> dict[str, tuple[float, float]]:
    """Calculate bootstrap confidence intervals for classification metrics."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional.")

    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal, nonzero lengths.")

    if n_bootstraps <= 0:
        raise ValueError("n_bootstraps must be positive.")

    if not 0 < ci_level < 1:
        raise ValueError("ci_level must be between 0 and 1.")

    classes = np.unique(y_true)
    rng = np.random.default_rng(random_state)

    if groups is not None:
        groups = np.asarray(groups)

        if groups.ndim != 1 or len(groups) != len(y_true):
            raise ValueError("groups must have the same length as y_true.")

        unique_groups = np.unique(groups)

        if len(unique_groups) < 2:
            raise ValueError("At least two distinct groups are required.")

        group_indices = {
            group: np.flatnonzero(groups == group)
            for group in unique_groups
        }

    scores = {
        "Accuracy": [],
        "Macro F1-Score": [],
        "Macro Specificity": [],
    }

    for _ in track(
        range(n_bootstraps),
        description="[cyan]Calculating CIs...",
        total=n_bootstraps,
    ):
        if groups is None:
            indices = rng.integers(0, len(y_true), size=len(y_true))
        else:
            sampled_groups = rng.choice(
                unique_groups,
                size=len(unique_groups),
                replace=True,
            )

            indices = np.concatenate([
                group_indices[group]
                for group in sampled_groups
            ])

        sample_true = y_true[indices]
        sample_pred = y_pred[indices]

        scores["Accuracy"].append(
            accuracy_score(sample_true, sample_pred)
        )

        scores["Macro F1-Score"].append(
            f1_score(
                sample_true,
                sample_pred,
                labels=classes,
                average="macro",
                zero_division=0,
            )
        )

        cm = confusion_matrix(
            sample_true,
            sample_pred,
            labels=classes,
        )

        true_negatives = cm.sum() - cm.sum(axis=1) - cm.sum(axis=0) + cm.diagonal()
        false_positives = cm.sum(axis=0) - cm.diagonal()

        denominators = true_negatives + false_positives

        class_specificities = np.divide(
            true_negatives,
            denominators,
            out=np.zeros_like(true_negatives, dtype=float),
            where=denominators != 0,
        )

        scores["Macro Specificity"].append(
            float(np.mean(class_specificities))
        )

    alpha = (1.0 - ci_level) / 2.0

    return {
        metric: (
            float(np.percentile(values, alpha * 100)),
            float(np.percentile(values, (1.0 - alpha) * 100)),
        )
        for metric, values in scores.items()
    }