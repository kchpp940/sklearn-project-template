import os
import pickle
import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from collections import OrderedDict
from typing import Optional, Dict, Any, List


@dataclass
class DataSchema:
    num_features: int
    dtype: str
    task_type: str
    feature_names: List[str]
    feature_order: List[int]
    stats: Dict[str, List[float]]

    @classmethod
    def from_training_data(cls, X_train: np.ndarray, config: Dict[str, Any]):
        num_features = X_train.shape[1]
        dtype = str(X_train.dtype)

        task_type = 'classification'
        if 'optimizer' in config:
            if 'Regression' in config['optimizer']:
                task_type = 'regression'

        feature_names = None
        if hasattr(X_train, 'columns'):
            feature_names = list(X_train.columns)

        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(num_features)]

        stats = {
            "mean": np.mean(X_train, axis=0).tolist(),
            "std": np.std(X_train, axis=0).tolist(),
            "min": np.min(X_train, axis=0).tolist(),
            "max": np.max(X_train, axis=0).tolist()
        }

        return cls(
            num_features=num_features,
            dtype=dtype,
            task_type=task_type,
            feature_names=feature_names,
            feature_order=list(range(num_features)),
            stats=stats
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DataSchema':
        return cls(**data)


@dataclass
class PredictionExamples:
    num_features: int
    num_samples: int
    task_type: str
    feature_names: List[str]
    examples: List[List[float]]

    @classmethod
    def from_schema(cls, schema: DataSchema, num_samples: int = 3):
        means = np.array(schema.stats["mean"])
        stds = np.array(schema.stats["std"])
        stds = np.where(stds == 0, 1.0, stds)

        examples = []
        for i in range(num_samples):
            if i == 0:
                sample = means - 0.6 * stds
            elif i == 1:
                sample = means - 0.2 * stds
            else:
                sample = means
            examples.append(sample.tolist())

        return cls(
            num_features=schema.num_features,
            num_samples=num_samples,
            task_type=schema.task_type,
            feature_names=schema.feature_names,
            examples=examples
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PredictionExamples':
        return cls(**data)


class ArtifactManager:
    MODEL_FILENAME = "model.pkl"
    CONFIG_FILENAME = "config.json"
    RUN_SUMMARY_FILENAME = "run_summary.json"
    DATA_SCHEMA_FILENAME = "data_schema.json"
    PREDICTION_EXAMPLES_FILENAME = "prediction_examples.json"

    def __init__(self, save_dir):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def _get_path(self, filename):
        return self.save_dir / filename

    def save_model(self, model):
        path = self._get_path(self.MODEL_FILENAME)
        with open(path, 'wb') as f:
            pickle.dump(model, f)
        return path

    def load_model(self):
        path = self._get_path(self.MODEL_FILENAME)
        with open(path, 'rb') as f:
            model = pickle.load(f)
        return model

    def save_config(self, config):
        path = self._get_path(self.CONFIG_FILENAME)
        with open(path, 'wt') as handle:
            json.dump(config, handle, indent=4, sort_keys=False)
        return path

    def load_config(self):
        path = self._get_path(self.CONFIG_FILENAME)
        with open(path, 'rt') as handle:
            return json.load(handle, object_hook=OrderedDict)

    def save_run_summary(self, summary):
        path = self._get_path(self.RUN_SUMMARY_FILENAME)
        with open(path, 'wt') as handle:
            json.dump(summary, handle, indent=4, sort_keys=False)
        return path

    def load_run_summary(self):
        path = self._get_path(self.RUN_SUMMARY_FILENAME)
        with open(path, 'rt') as handle:
            return json.load(handle, object_hook=OrderedDict)

    def save_data_schema(self, schema):
        path = self._get_path(self.DATA_SCHEMA_FILENAME)
        data = schema.to_dict() if isinstance(schema, DataSchema) else schema
        with open(path, 'wt') as handle:
            json.dump(data, handle, indent=4, sort_keys=False)
        return path

    def load_data_schema(self):
        path = self._get_path(self.DATA_SCHEMA_FILENAME)
        if not path.exists():
            raise FileNotFoundError(
                f"data_schema.json not found in {self.save_dir}. "
                "This file is required for prediction examples. "
                "Please ensure the run was saved with data_schema included."
            )
        with open(path, 'rt') as handle:
            return DataSchema.from_dict(json.load(handle))

    def save_prediction_examples(self, examples):
        path = self._get_path(self.PREDICTION_EXAMPLES_FILENAME)
        data = examples.to_dict() if isinstance(examples, PredictionExamples) else examples
        with open(path, 'wt') as handle:
            json.dump(data, handle, indent=4, sort_keys=False)
        return path

    def load_prediction_examples(self):
        self.load_data_schema()

        path = self._get_path(self.PREDICTION_EXAMPLES_FILENAME)
        if not path.exists():
            raise FileNotFoundError(
                f"prediction_examples.json not found in {self.save_dir}. "
                "This file should be generated alongside data_schema.json."
            )
        with open(path, 'rt') as handle:
            return PredictionExamples.from_dict(json.load(handle))

    def save_report(self, report, filename):
        path = self._get_path(filename)
        with open(path, "w") as text_file:
            text_file.write(report)
        return path

    def load_report(self, filename):
        path = self._get_path(filename)
        with open(path, "r") as text_file:
            return text_file.read()

    def get_artifact_path(self, filename):
        return self._get_path(filename)

    def list_artifacts(self):
        return list(self.save_dir.glob('*'))
