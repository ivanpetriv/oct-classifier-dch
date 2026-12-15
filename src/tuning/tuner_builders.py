from typing import TypeVar

import optuna
from pydantic import BaseModel

from config.oct_config import (
    ClassificationOption,
    DimensionalityReductionOption,
    FeatureExtractionOption,
    PreprocessingOption,
)
from tuning.search_space import (
    ClassifierTuners,
    FeatureExtractorTuners,
    PreprocessingTuners,
    ReducerTuners,
)

T = TypeVar("T", bound=BaseModel)


def _create_tuned_config(
    configs: list[T],
    registry: dict,
    trial: optuna.Trial,
    *,
    indexed_prefix: bool = False,
) -> list[T]:
    """Builds updated configuration models using Optuna suggestions."""
    tuned_configs: list[T] = []

    for index, config in enumerate(configs):
        config_dict = config.model_dump(exclude_none=False)
        config_class = type(config)

        for name, params in config_dict.items():
            tuner_fn = registry.get(name)

            if tuner_fn is None:
                continue

            prefix = f"{name}_{index}" if indexed_prefix else name
            tuned_params = tuner_fn(trial, prefix=prefix)

            params.update(tuned_params)

        tuned_configs.append(config_class.model_validate(config_dict))

    return tuned_configs


def create_preprocessing_tuner(
    preprocessing_config: list[PreprocessingOption],
    trial: optuna.Trial,
) -> list[PreprocessingOption]:
    return _create_tuned_config(
        preprocessing_config,
        PreprocessingTuners.REGISTRY,
        trial,
        indexed_prefix=True,
    )


def create_feature_extraction_tuner(
    extraction_config: list[FeatureExtractionOption],
    trial: optuna.Trial,
) -> list[FeatureExtractionOption]:
    return _create_tuned_config(
        extraction_config,
        FeatureExtractorTuners.REGISTRY,
        trial,
        indexed_prefix=True,
    )


def create_dimensionality_reduction_tuner(
    reduction_config: list[DimensionalityReductionOption],
    trial: optuna.Trial,
) -> list[DimensionalityReductionOption]:
    return _create_tuned_config(
        reduction_config,
        ReducerTuners.REGISTRY,
        trial,
    )


def create_classification_tuner(
    classification_config: list[ClassificationOption],
    trial: optuna.Trial,
) -> list[ClassificationOption]:
    return _create_tuned_config(
        classification_config,
        ClassifierTuners.REGISTRY,
        trial,
    )
