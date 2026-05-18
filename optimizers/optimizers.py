from base import BaseOptimizer
from sklearn.metrics import classification_report, mean_absolute_error


class OptimizerClassification(BaseOptimizer):
    def get_task_type(self):
        return "classification"

    def calculate_metrics(self, y_true, y_pred):
        return classification_report(y_true, y_pred, output_dict=True)

    def format_test_metrics(self, y_test, y_pred):
        return str(classification_report(y_test, y_pred))


class OptimizerRegression(BaseOptimizer):
    def get_task_type(self):
        return "regression"

    def calculate_metrics(self, y_true, y_pred):
        mae = mean_absolute_error(y_true, y_pred)
        return {"mae": mae}

    def format_test_metrics(self, y_test, y_pred):
        mae = mean_absolute_error(y_test, y_pred)
        return f"MAE: {mae:.4f}"
