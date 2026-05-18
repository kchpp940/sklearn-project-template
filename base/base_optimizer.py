import os
import pickle
from datetime import datetime
from sklearn.utils import shuffle
import numpy as np
from abc import abstractmethod
from utils import write_json


class BaseOptimizer():
    def __init__(self, model, data_loader, search_method, config):
        self.X_train, self.y_train = data_loader.get_data()
        self.model = model
        self.search_method = search_method
        self.save_dir = config.save_dir
        self.debug = config.debug
        self.config = config
        self.data_loader = data_loader
        self.run_summary = {
            "experiment_info": {
                "name": config["name"],
                "run_id": os.path.basename(str(config.save_dir)),
                "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            },
            "dataset_info": self._build_dataset_info(config),
            "model_info": {
                "type": config["model"]["type"],
                "pipeline": config["model"]["args"]["pipeline"],
                "unions": config["model"]["args"]["unions"]
            },
            "search_method": {
                "type": config["search_method"]["type"],
                "args": config["search_method"]["args"]
            },
            "score_config": {
                "direction": None,
                "metric": None
            },
            "best_params": {},
            "metrics": {
                "train": {},
                "test": {}
            },
            "model_path": os.path.join(str(config.save_dir), "model.pkl")
        }

    def _build_dataset_info(self, config):
        info = {
            "type": config["data_loader"]["type"],
            "n_train_samples": len(self.y_train),
            "n_features": self.X_train.shape[1]
        }
        return info

    def _perform_grid_search(self):
        # sorted(sklearn.metrics.SCORERS.keys()) -> get available metrics
        self.search_method.fit(self.X_train, self.y_train)
        return self.search_method

    def _save_model(self, model):
        save_path = os.path.join(self.save_dir, "model.pkl")
        with open(save_path,'wb') as f:
            pickle.dump(model, f)

    def load_model(self):
        load_path = os.path.join(self.save_dir, "model.pkl")
        with open(load_path, 'rb') as f:
            model = pickle.load(f)
            print(model)
        return model

    def save_report(self, report, name_txt):
        save_path = os.path.join(self.save_dir, name_txt)
        with open(save_path, "w") as text_file:
            text_file.write(report)

    def save_run_summary(self):
        save_path = os.path.join(self.save_dir, "run_summary.json")
        write_json(self.run_summary, save_path)
        print(f"Run summary saved to: {save_path}")

    def update_train_metrics(self, best_score, best_score_std):
        self.run_summary["metrics"]["train"] = {
            "best_score": float(best_score),
            "best_score_std": float(best_score_std)
        }

    def update_test_metrics(self, y_test, y_pred):
        pass

    def optimize(self):
        if self.debug:
            self._debug_true()
        else:
            self._debug_false()

    def _debug_false(self):
        gs = self._perform_grid_search()
        model = self.fitted_model(gs)
        train_report = self.create_train_report(gs)
        self._save_model(model)
        self.save_report(train_report, "report_train.txt")
        self.save_run_summary()

    def _debug_true(self):
        x = self.X_train
        y = self.y_train
        # for each parameter take just the first element from param_grid
        if hasattr(self.search_method, "param_grid"):
            param_grid = self.search_method.param_grid[0].copy()
            for param in param_grid.keys():
                param_grid[param] = param_grid[param][0]

            self.model.set_params(**param_grid)

            print("-----------------------------------------------------------------")
            print("Model architecture:")
            print("input: {}".format(x.shape))
            for layer in self.model:
                if hasattr(layer, "fit_transform"):
                    x = layer.fit_transform(x,y)
                elif hasattr(layer, "fit") and hasattr(layer, "predict"):
                    layer.fit(x,y)
                    x = layer.predict(x)
                else:
                    x = np.array([])
                    print(f"Warning: {layer} layer dimensions wrong!")

                print("layer {}: {}".format(layer, x.shape))
            print("-----------------------------------------------------------------")
        else:
            print("\n Error: Debug option only available for GridSearch")
        quit()

    def create_train_report(self, cor):
        '''Should return report from training'''
        return "Train report not configured."

    def create_test_report(self, y_test, y_pred):
        '''Should return report from testing'''
        return "Test report not configured."

    @abstractmethod
    def fitted_model(self, cor):
        '''Should return fitted model'''
        raise NotImplementedError


