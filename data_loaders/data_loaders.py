from base import BaseDataLoader
from data_loaders import data_handler
from sklearn.datasets import load_iris, load_diabetes


class Classification(BaseDataLoader):
    def __init__(self, data_path, shuffle, test_split, random_state, stratify, training):
        '''set data_path in configs if data localy stored'''

        X, y = load_iris(return_X_y=True)
        data_handler.X_data = X
        data_handler.y_data = y

        super().__init__(data_handler, shuffle, test_split, random_state, stratify, training)


class Regression(BaseDataLoader):
    def __init__(self, data_path, shuffle, test_split, random_state, stratify, training):
        '''set data_path in configs if data localy stored'''

        # Using scikit-learn built-in diabetes dataset (10 features, 442 samples).
        # Replaces deprecated load_boston (removed in sklearn >= 1.2).
        # Config PCA__n_components must be <= 10. See dataset_info in config_regression.json.
        X, y = load_diabetes(return_X_y=True)
        data_handler.X_data = X
        data_handler.y_data = y
        data_handler.X_data_test = None
        data_handler.y_data_test = None

        super().__init__(data_handler, shuffle, test_split, random_state, stratify, training)
