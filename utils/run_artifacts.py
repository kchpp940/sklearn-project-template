import os
import json
import pickle
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, List


@dataclass
class RunResult:
    model: Any
    X_train: np.ndarray
    y_train: np.ndarray
    train_report: str
    config: Dict[str, Any]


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


class RunArtifacts:
    def __init__(self, save_dir: str):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, filename: str) -> Path:
        return self.save_dir / filename

    def save_model(self, model) -> Path:
        path = self._path("model.pkl")
        with open(path, 'wb') as f:
            pickle.dump(model, f)
        return path

    def load_model(self) -> Any:
        path = self._path("model.pkl")
        with open(path, 'rb') as f:
            return pickle.load(f)

    def save_data_schema(self, schema: DataSchema) -> Path:
        path = self._path("data_schema.json")
        with open(path, 'w') as f:
            json.dump(schema.to_dict(), f, indent=4)
        return path

    def load_data_schema(self) -> DataSchema:
        path = self._path("data_schema.json")
        if not path.exists():
            raise FileNotFoundError(
                f"data_schema.json not found in {self.save_dir}. "
                "This file is required for prediction examples. "
                "Please ensure the run was saved with data_schema included."
            )
        with open(path, 'r') as f:
            return DataSchema.from_dict(json.load(f))

    def save_prediction_examples(self, examples: PredictionExamples) -> Path:
        path = self._path("prediction_examples.json")
        with open(path, 'w') as f:
            json.dump(examples.to_dict(), f, indent=4)
        return path

    def load_prediction_examples(self) -> PredictionExamples:
        self.load_data_schema()
        
        path = self._path("prediction_examples.json")
        if not path.exists():
            raise FileNotFoundError(
                f"prediction_examples.json not found in {self.save_dir}. "
                "This file should be generated alongside data_schema.json."
            )
        with open(path, 'r') as f:
            return PredictionExamples.from_dict(json.load(f))

    def save_report(self, report: str, filename: str) -> Path:
        path = self._path(filename)
        with open(path, 'w') as f:
            f.write(report)
        return path

    def load_report(self, filename: str) -> str:
        path = self._path(filename)
        with open(path, 'r') as f:
            return f.read()

    def save_all(self, result: RunResult) -> Dict[str, Path]:
        schema = DataSchema.from_training_data(result.X_train, result.config)
        examples = PredictionExamples.from_schema(schema)
        
        paths = {
            "model": self.save_model(result.model),
            "data_schema": self.save_data_schema(schema),
            "prediction_examples": self.save_prediction_examples(examples),
            "train_report": self.save_report(result.train_report, "report_train.txt"),
            "config": self.save_report(json.dumps(result.config, indent=4), "config.json")
        }
        
        return paths

    def save_run_summary(self, summary: Dict[str, Any]) -> Path:
        path = self._path("run_summary.json")
        with open(path, 'w') as f:
            json.dump(summary, f, indent=4)
        return path

    def load_run_summary(self) -> Dict[str, Any]:
        path = self._path("run_summary.json")
        if not path.exists():
            raise FileNotFoundError(f"run_summary.json not found in {self.save_dir}")
        with open(path, 'r') as f:
            return json.load(f)

    def predict_with_examples(self, model=None) -> Dict[str, Any]:
        if model is None:
            model = self.load_model()
        
        examples_data = self.load_prediction_examples()
        
        X_examples = np.array(examples_data.examples)
        predictions = model.predict(X_examples)
        
        result = {
            "model_type": examples_data.task_type,
            "num_samples": len(examples_data.examples),
            "predictions": predictions.tolist(),
            "input_examples": examples_data.examples,
            "feature_names": examples_data.feature_names
        }
        
        if hasattr(model, 'predict_proba') and examples_data.task_type == 'classification':
            probabilities = model.predict_proba(X_examples)
            result["confidence"] = {
                "probabilities": probabilities.tolist(),
                "max_probability": np.max(probabilities, axis=1).tolist(),
                "classes": model.classes_.tolist() if hasattr(model, 'classes_') else None
            }
        
        return result
