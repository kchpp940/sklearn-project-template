
from sklearn.utils.fixes import loguniform
from scipy.stats import randint
from sklearn.experimental import enable_halving_search_cv  # noqa
import sklearn.model_selection as model_selection_
import skopt as skopt_
from skopt.space import Real, Categorical, Integer


def _validate_tuned_parameters(pipeline, tuned_parameters):
    valid_params = set(pipeline.get_params().keys())
    for param_group in tuned_parameters:
        for param_name in param_group:
            if param_name not in valid_params:
                raise ValueError(
                    f"Parameter '{param_name}' in tuned_parameters is not valid. "
                    f"Available parameters: {sorted(valid_params)}"
                )


def modify_params(tuned_parameters, search_type, pipeline):
    _validate_tuned_parameters(pipeline, tuned_parameters)

    assert search_type == "GridSearchCV" or \
            search_type == "RandomizedSearchCV" or \
            search_type == "HalvingGridSearchCV" or \
            search_type == "HalvingGridSearchCV" or \
            search_type == "BayesSearchCV" , \
            f"Search type {search_type} not supported."

    if "Grid" in search_type:
        param_key = 'param_grid'
        param_value = tuned_parameters

    elif search_type == "BayesSearchCV":
        for method_name in tuned_parameters[0]:
            temp = tuned_parameters[0][method_name]
            if len(temp) == 3 and temp[0] == 'RS':
                tuned_parameters[0][method_name] = Real(temp[1], temp[2], prior="log-uniform")
            elif len(temp) == 3 and temp[0] == 'RSI':
                tuned_parameters[0][method_name] = Integer(temp[1], temp[2], prior="uniform")
            else:
                tuned_parameters[0][method_name] = Categorical(temp)
        param_key = 'search_spaces'
        param_value = tuned_parameters

    else:
        for method_name in tuned_parameters[0]:
            temp = tuned_parameters[0][method_name]
            if len(temp) == 3 and temp[0] == 'RS':
                tuned_parameters[0][method_name] = loguniform(temp[1], temp[2])
            elif len(temp) == 3 and temp[0] == 'RSI':
                tuned_parameters[0][method_name] = randint(temp[1], temp[2])
        param_key = 'param_distributions'
        param_value = tuned_parameters

    return param_key, param_value


def get_lib(search_type):
    if search_type == "GridSearchCV" or \
            search_type == "RandomizedSearchCV" or \
            search_type == "HalvingGridSearchCV" or \
            search_type == "HalvingRandomSearchCV":
        return model_selection_
    elif search_type == "BayesSearchCV":
        return skopt_

