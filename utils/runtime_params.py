from utils.config_schema import VALID_SEARCH_TYPES
from utils.parse_params import _process_tuned_parameters, _get_search_lib


class SearchParams:
    def __init__(self, search_type, param_arg_name, processed_params, search_lib):
        self.search_type = search_type
        self.param_arg_name = param_arg_name
        self.processed_params = processed_params
        self.search_lib = search_lib


class RuntimeParams:
    def __init__(self, config):
        self.name = config["name"]
        self.debug = config["debug"]
        self.test_model = config["test_model"]
        self.save_dir = config["save_dir"]

        self.mnt, self.scoring = config["score"].split()

        self.model_spec = dict(config["model"])
        self.optimizer_name = config["optimizer"]
        self.data_loader_spec = dict(config["data_loader"])
        self.cross_val_spec = dict(config["cross_validation"])
        self.search_method_spec = dict(config["search_method"])

        param_arg_name, processed_params = _process_tuned_parameters(
            config["search_method"]["type"],
            config["tuned_parameters"]
        )
        search_lib = _get_search_lib(config["search_method"]["type"])

        self.search_params = SearchParams(
            search_type=config["search_method"]["type"],
            param_arg_name=param_arg_name,
            processed_params=processed_params,
            search_lib=search_lib
        )
