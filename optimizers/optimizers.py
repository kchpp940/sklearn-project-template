import numpy as np
from base import BaseOptimizer
from sklearn.metrics import classification_report, mean_absolute_error
from utils.logger import get_logger, set_stage


class OptimizerClassification(BaseOptimizer):
    def __init__(self, model, data_loader, search_method, scoring, mnt, config):
        self.scoring = scoring
        self.mnt = mnt
        super().__init__(model, data_loader, search_method, config)

    def fitted_model(self, cor):
        logger = get_logger()
        set_stage('model_fitting')
        clf_results = cor.cv_results_
        params = np.array(clf_results["params"])
        means = clf_results["mean_test_score"]

        if self.mnt == 'min':
            sort_idx = np.argsort(means)
        if self.mnt == 'max':
            sort_idx = np.argsort(means)[::-1]

        params_sorted = params[sort_idx]
        best_params = params_sorted[0]
        logger.info(f"Best parameters found: {best_params}")
        self.model.set_params(**best_params)
        self.model.fit(self.X_train, self.y_train)

        return self.model

    def create_train_report(self, cor):
        logger = get_logger()
        set_stage('report_generation')
        logger.info(f"Optimizing for: {self.scoring}")
        logger.info("_________________")

        clf_results = cor.cv_results_
        params = np.array(clf_results["params"])
        means = clf_results["mean_test_score"]
        stds = clf_results["std_test_score"]

        if self.mnt == 'min':
            sort_idx = np.argsort(means)
        if self.mnt == 'max':
            sort_idx = np.argsort(means)[::-1]

        indexes = np.arange(len(means))

        indexes_sorted = indexes[sort_idx]
        means_sorted = means[sort_idx]
        stds_sorted = stds[sort_idx]
        params_sorted = params[sort_idx]

        train_report = f"###   Optimizing for {self.scoring}   ###\n\n"
        for idx, mean, std, params_ in zip(indexes_sorted, means_sorted, stds_sorted, params_sorted):
            log_msg = "%d   %0.3f (+/-%0.03f) for %r" % (idx, mean, std * 2, params_)
            logger.info(log_msg)
            train_report += f"{mean:.3f}  +/-{std*2:.3f}  for  {params_}\n"
        train_report += f"\n###   Best model:   ###\n\n {str(self.model)}"
        train_report += f"\n Number of samples used for training: {len(self.y_train)}"

        return train_report

    def create_test_report(self, y_test, y_pred):
        logger = get_logger()
        set_stage('test_report')
        test_report = str(classification_report(y_test, y_pred))
        logger.info("\n Report on test data:")
        logger.info(test_report)
        test_report += f"\n\n True Values:\n {y_test}"
        test_report += f"\n Pred Values:\n {y_pred}"
        return test_report



class OptimizerRegression(BaseOptimizer):
    def __init__(self, model, data_loader, search_method, scoring, mnt, config):
        self.scoring = scoring
        self.mnt = mnt
        super().__init__(model, data_loader, search_method, config)

    def fitted_model(self, cor):
        logger = get_logger()
        set_stage('model_fitting')
        clf_results = cor.cv_results_
        params = np.array(clf_results["params"])
        means = clf_results["mean_test_score"]

        if self.mnt == 'min':
            sort_idx = np.argsort(means)
        if self.mnt == 'max':
            sort_idx = np.argsort(means)[::-1]

        params_sorted = params[sort_idx]
        best_params = params_sorted[0]
        logger.info(f"Best parameters found: {best_params}")
        self.model.set_params(**best_params)
        self.model.fit(self.X_train, self.y_train)

        return self.model

    def create_train_report(self, cor):
        logger = get_logger()
        set_stage('report_generation')
        logger.info(f"Optimizing for: {self.scoring}")
        logger.info("_________________")

        clf_results = cor.cv_results_
        params = np.array(clf_results["params"])
        means = clf_results["mean_test_score"]
        stds = clf_results["std_test_score"]

        if self.mnt == 'min':
            sort_idx = np.argsort(means)
        if self.mnt == 'max':
            sort_idx = np.argsort(means)[::-1]

        indexes = np.arange(len(means))

        indexes_sorted = indexes[sort_idx]
        means_sorted = means[sort_idx]
        stds_sorted = stds[sort_idx]
        params_sorted = params[sort_idx]

        train_report = f"###   Optimizing for {self.scoring}   ###\n\n"
        for idx, mean, std, params_ in zip(indexes_sorted, means_sorted, stds_sorted, params_sorted):
            log_msg = "%d   %0.3f (+/-%0.03f) for %r" % (idx, mean, std * 2, params_)
            logger.info(log_msg)
            train_report += f"{mean:.3f}  +/-{std*2:.3f}  for  {params_}\n"
        train_report += f"\n###   Best model:   ###\n\n {str(self.model)}"
        train_report += f"\n Number of samples used for training: {len(self.y_train)}"

        return train_report

    def create_test_report(self, y_test, y_pred):
        logger = get_logger()
        set_stage('test_report')
        mae = mean_absolute_error(y_test, y_pred)
        test_report = f"True Values:\n {y_test}"
        test_report += f"\n Pred Values:\n {y_pred}"
        test_report += f"\n MAE: \n {mae}"
        logger.info(test_report)
        return test_report
