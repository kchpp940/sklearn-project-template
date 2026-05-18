import os
import json
import pickle
from abc import abstractmethod, ABC
import numpy as np


class BaseOptimizer(ABC):
    def __init__(self, model, data_loader, search_method, scoring, mnt, config):
        self.X_train, self.y_train = data_loader.get_data()
        self.model = model
        self.search_method = search_method
        self.scoring = scoring
        self.mnt = mnt
        self.save_dir = config.save_dir
        self.debug = config.debug
        self.config = config

    def optimize(self):
        if self.debug:
            self._debug_true()
        else:
            self._debug_false()

    def _debug_false(self):
        gs = self._perform_grid_search()
        model = self.fitted_model(gs)
        train_report = self.create_train_report(gs)
        run_summary = self.get_run_summary(gs)
        self._save_model(model)
        self.save_report(train_report, "report_train.txt")
        self._save_run_summary(run_summary)

    def _debug_true(self):
        x = self.X_train
        y = self.y_train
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
                    x = layer.fit_transform(x, y)
                elif hasattr(layer, "fit") and hasattr(layer, "predict"):
                    layer.fit(x, y)
                    x = layer.predict(x)
                else:
                    x = np.array([])
                    print(f"Warning: {layer} layer dimensions wrong!")

                print("layer {}: {}".format(layer, x.shape))
            print("-----------------------------------------------------------------")
        else:
            print("\n Error: Debug option only available for GridSearch")
        quit()

    def _perform_grid_search(self):
        self.search_method.fit(self.X_train, self.y_train)
        return self.search_method

    def _get_sorted_cv_results(self, cor):
        results = cor.cv_results_
        params = np.array(results["params"])
        means = results["mean_test_score"]
        stds = results["std_test_score"]

        if self.mnt == 'min':
            sort_idx = np.argsort(means)
        if self.mnt == 'max':
            sort_idx = np.argsort(means)[::-1]

        indexes = np.arange(len(means))
        return {
            'indexes_sorted': indexes[sort_idx],
            'means_sorted': means[sort_idx],
            'stds_sorted': stds[sort_idx],
            'params_sorted': params[sort_idx]
        }

    def fitted_model(self, cor):
        sorted_results = self._get_sorted_cv_results(cor)
        best_params = sorted_results['params_sorted'][0]
        self.model.set_params(**best_params)
        self.model.fit(self.X_train, self.y_train)
        return self.model

    def create_train_report(self, cor):
        print("Optimizing for: ", self.scoring)
        print("_________________")

        sorted_results = self._get_sorted_cv_results(cor)

        train_report = f"###   Optimizing for {self.scoring}   ###\n\n"
        for idx, mean, std, params_ in zip(
            sorted_results['indexes_sorted'],
            sorted_results['means_sorted'],
            sorted_results['stds_sorted'],
            sorted_results['params_sorted']
        ):
            print("%d   %0.3f (+/-%0.03f) for %r"
                % (idx, mean, std * 2, params_))
            train_report += f"{mean:.3f}  +/-{std*2:.3f}  for  {params_}\n"
        train_report += f"\n###   Best model:   ###\n\n {str(self.model)}"
        train_report += f"\n Number of samples used for training: {len(self.y_train)}"

        return train_report

    def create_test_report(self, y_test, y_pred):
        report = self._build_test_report_header()
        report += self._build_test_metrics_section(y_test, y_pred)
        report += self._build_test_predictions_section(y_test, y_pred)
        self._print_test_report(report)
        return report

    def _build_test_report_header(self):
        return ""

    def _build_test_metrics_section(self, y_test, y_pred):
        return self.format_test_metrics(y_test, y_pred)

    def _build_test_predictions_section(self, y_test, y_pred):
        return f"\n\n True Values:\n {y_test}\n Pred Values:\n {y_pred}"

    def _print_test_report(self, report):
        print("\n Report on test data:")
        print(report)

    def _save_model(self, model):
        save_path = os.path.join(self.save_dir, "model.pkl")
        with open(save_path, 'wb') as f:
            pickle.dump(model, f)

    def load_model(self):
        load_path = os.path.join(self.save_dir, "model.pkl")
        with open(load_path, 'rb') as f:
            model = pickle.load(f)
        return model

    def save_report(self, report, name_txt):
        save_path = os.path.join(self.save_dir, name_txt)
        with open(save_path, "w") as text_file:
            text_file.write(report)

    def _save_run_summary(self, run_summary):
        save_path = os.path.join(self.save_dir, "run_summary.json")
        with open(save_path, "w") as f:
            json.dump(run_summary, f, indent=2, default=str)

    def get_run_summary(self, cor):
        sorted_results = self._get_sorted_cv_results(cor)
        best_params = sorted_results['params_sorted'][0]
        y_pred_train = self.model.predict(self.X_train)
        metrics = self.calculate_metrics(self.y_train, y_pred_train)

        cv_results_ranked = []
        for idx, mean, std, params_ in zip(
            sorted_results['indexes_sorted'],
            sorted_results['means_sorted'],
            sorted_results['stds_sorted'],
            sorted_results['params_sorted']
        ):
            cv_results_ranked.append({
                'rank': int(idx),
                'mean_score': float(mean),
                'std_score': float(std),
                'params': params_
            })

        return {
            'task_type': self.get_task_type(),
            'scoring': self.scoring,
            'optimization_direction': self.mnt,
            'num_samples': len(self.y_train),
            'best_params': best_params,
            'best_cv_score': float(sorted_results['means_sorted'][0]),
            'best_cv_std': float(sorted_results['stds_sorted'][0]),
            'training_metrics': metrics,
            'cv_results_ranked': cv_results_ranked,
            'model_config': str(self.model)
        }

    def add_test_metrics_to_summary(self, y_test, y_pred):
        test_metrics = self.calculate_metrics(y_test, y_pred)
        summary_path = os.path.join(self.save_dir, "run_summary.json")
        if os.path.exists(summary_path):
            with open(summary_path, 'r') as f:
                run_summary = json.load(f)
            run_summary['test_metrics'] = test_metrics
            run_summary['num_test_samples'] = len(y_test)
            with open(summary_path, 'w') as f:
                json.dump(run_summary, f, indent=2, default=str)

    @abstractmethod
    def get_task_type(self):
        pass

    @abstractmethod
    def calculate_metrics(self, y_true, y_pred):
        pass

    @abstractmethod
    def format_test_metrics(self, y_test, y_pred):
        pass
