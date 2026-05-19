from pathlib import Path
from utils import read_json, ConfigParser, write_json
import data_loaders.data_loaders as data_loaders_
import optimizers.optimizers as optimizers_


def _load_run_config(run_dir):
    config_path = Path(run_dir) / 'config.json'
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found in run directory: {config_path}")
    config_dict = read_json(config_path)
    return ConfigParser(config_dict, run_id='')


def _load_run_model(config):
    Optimizer = config.import_module('optimizer', optimizers_)
    optim = Optimizer(model=None, data_loader=None, search_method=None,
                      scoring=None, mnt=None, config=config)
    return optim.load_model()


def predict(run_dir, output_path=None, with_probability=False):
    config = _load_run_config(run_dir)
    model = _load_run_model(config)

    data_loader = config.init_obj('data_loader', data_loaders_, **{'training': False})
    X, y = data_loader.get_data()

    predictions = model.predict(X)

    result = {
        "model_type": config['name'],
        "num_samples": len(predictions),
        "predictions": predictions.tolist() if hasattr(predictions, 'tolist') else list(predictions),
    }

    if with_probability and hasattr(model, 'predict_proba'):
        proba = model.predict_proba(X)
        result["confidence"] = {
            "probabilities": proba.tolist(),
            "max_probability": proba.max(axis=1).tolist(),
            "classes": model.classes_.tolist() if hasattr(model, 'classes_') else []
        }

    output_path = Path(output_path) if output_path else Path(run_dir) / 'predict_result.json'
    write_json(result, output_path)
    return output_path
