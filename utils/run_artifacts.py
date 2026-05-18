import os
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from collections import OrderedDict

from utils import read_json, write_json


def extract_data_schema(X, feature_names=None):
    schema = OrderedDict([
        ('n_features', X.shape[1]),
        ('dtype', str(X.dtype))
    ])
    if feature_names is not None:
        schema['feature_names'] = list(feature_names)
    return schema


class RunArtifacts:
    def __init__(self, save_dir):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self._artifacts = {}

    @classmethod
    def from_config(cls, config):
        return cls(config.save_dir)

    def save_config(self, config):
        write_json(config, self.save_dir / 'config.json')
        self._artifacts['config'] = config

    def save_model(self, model):
        with open(self.save_dir / 'model.pkl', 'wb') as f:
            pickle.dump(model, f)
        self._artifacts['model'] = model

    def save_data_schema(self, schema):
        write_json(schema, self.save_dir / 'data_schema.json')
        self._artifacts['data_schema'] = schema

    def save_report(self, report, name):
        save_path = self.save_dir / name
        with open(save_path, 'w') as f:
            f.write(report)
        self._artifacts[name] = report

    def save_summary(self, summary, name='run_summary.json'):
        write_json(summary, self.save_dir / name)
        self._artifacts[name] = summary

    def save_file(self, name, content):
        save_path = self.save_dir / name
        if isinstance(content, (dict, list, OrderedDict)):
            write_json(content, save_path)
        elif isinstance(content, (np.ndarray, pd.DataFrame)):
            if isinstance(content, pd.DataFrame):
                content.to_csv(save_path, index=False)
            else:
                np.savetxt(save_path, content)
        elif isinstance(content, str):
            with open(save_path, 'w') as f:
                f.write(content)
        elif isinstance(content, bytes):
            with open(save_path, 'wb') as f:
                f.write(content)
        else:
            with open(save_path, 'wb') as f:
                pickle.dump(content, f)
        self._artifacts[name] = content

    def save_all(self, config=None, model=None, data_schema=None,
                 train_report=None, test_report=None, summary=None,
                 extra_files=None):
        if config is not None:
            self.save_config(config)
        if model is not None:
            self.save_model(model)
        if data_schema is not None:
            self.save_data_schema(data_schema)
        if train_report is not None:
            self.save_report(train_report, 'report_train.txt')
        if test_report is not None:
            self.save_report(test_report, 'report_test.txt')
        if summary is not None:
            self.save_summary(summary)
        if extra_files:
            for name, content in extra_files.items():
                self.save_file(name, content)

    def load_config(self):
        return read_json(self.save_dir / 'config.json')

    def load_model(self):
        with open(self.save_dir / 'model.pkl', 'rb') as f:
            return pickle.load(f)

    def load_data_schema(self):
        return read_json(self.save_dir / 'data_schema.json')

    def load_report(self, name):
        with open(self.save_dir / name, 'r') as f:
            return f.read()

    def load_file(self, name):
        path = self.save_dir / name
        if not path.exists():
            return None
        suffix = path.suffix.lower()
        if suffix == '.json':
            return read_json(path)
        elif suffix == '.txt':
            with open(path, 'r') as f:
                return f.read()
        elif suffix in ('.csv', '.npy', '.pkl'):
            if suffix == '.csv':
                return pd.read_csv(path)
            elif suffix == '.npy':
                return np.load(path)
            else:
                with open(path, 'rb') as f:
                    return pickle.load(f)
        else:
            with open(path, 'rb') as f:
                return f.read()

    def list_artifacts(self):
        return [p.name for p in self.save_dir.iterdir() if p.is_file()]

    def exists(self, name):
        return (self.save_dir / name).exists()

    @property
    def artifacts(self):
        return self._artifacts.copy()
