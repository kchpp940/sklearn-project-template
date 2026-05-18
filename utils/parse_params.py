from sklearn.utils.fixes import loguniform
from scipy.stats import randint
from sklearn.experimental import enable_halving_search_cv  # noqa
import sklearn.model_selection as model_selection_
import skopt as skopt_
from skopt.space import Real, Categorical, Integer
from utils.config_schema import VALID_SEARCH_TYPES


def _process_tuned_parameters(search_type, tuned_parameters):
    assert search_type in VALID_SEARCH_TYPES, (
        f"Search type '{search_type}' not supported."
    )

    processed = [dict(p) for p in tuned_parameters]

    if "Grid" in search_type:
        param_arg_name = "param_grid"
        processed_params = processed

    elif search_type == "BayesSearchCV":
        param_arg_name = "search_spaces"
        for param_dict in processed:
            for method_name, temp in param_dict.items():
                if len(temp) == 3 and temp[0] == "RS":
                    param_dict[method_name] = Real(temp[1], temp[2], prior="log-uniform")
                elif len(temp) == 3 and temp[0] == "RSI":
                    param_dict[method_name] = Integer(temp[1], temp[2], prior="uniform")
                else:
                    param_dict[method_name] = Categorical(temp)
        processed_params = processed

    else:
        param_arg_name = "param_distributions"
        for param_dict in processed:
            for method_name, temp in param_dict.items():
                if len(temp) == 3 and temp[0] == "RS":
                    param_dict[method_name] = loguniform(temp[1], temp[2])
                elif len(temp) == 3 and temp[0] == "RSI":
                    param_dict[method_name] = randint(temp[1], temp[2])
        processed_params = processed

    return param_arg_name, processed_params


def _get_search_lib(search_type):
    if search_type in [
        "GridSearchCV",
        "RandomizedSearchCV",
        "HalvingGridSearchCV",
        "HalvingRandomSearchCV",
    ]:
        return model_selection_
    elif search_type == "BayesSearchCV":
        return skopt_
    raise ValueError(f"Unknown search type: {search_type}")


def modify_params(search_method_params, config):
    import warnings
    warnings.warn(
        "modify_params is deprecated, use RuntimeParams instead",
        DeprecationWarning,
        stacklevel=2
    )

    tuned_parameters = config["tuned_parameters"]
    search_type = config["search_method"]["type"]

    param_arg_name, processed_params = _process_tuned_parameters(search_type, tuned_parameters)
    search_method_params[param_arg_name] = processed_params
    return search_method_params, search_type


def get_lib(search_type):
    import warnings
    warnings.warn(
        "get_lib is deprecated, use RuntimeParams instead",
        DeprecationWarning,
        stacklevel=2
    )
    return _get_search_lib(search_type)
