VALID_SEARCH_TYPES = [
    "GridSearchCV",
    "RandomizedSearchCV",
    "HalvingGridSearchCV",
    "HalvingRandomSearchCV",
    "BayesSearchCV",
]

REQUIRED_TOP_LEVEL_KEYS = [
    "name",
    "model",
    "tuned_parameters",
    "optimizer",
    "search_method",
    "cross_validation",
    "data_loader",
    "score",
    "save_dir",
    "debug",
    "test_model",
]

REQUIRED_OBJ_KEYS = ["type", "args"]


def validate_config(config):
    for key in REQUIRED_TOP_LEVEL_KEYS:
        assert key in config, f"Missing required config key: '{key}'"

    for section in ["model", "search_method", "cross_validation", "data_loader"]:
        _validate_object_section(config, section)

    search_type = config["search_method"]["type"]
    assert search_type in VALID_SEARCH_TYPES, (
        f"Search type '{search_type}' not supported. "
        f"Valid types: {', '.join(VALID_SEARCH_TYPES)}"
    )

    score_parts = config["score"].split()
    assert len(score_parts) == 2, (
        f"Invalid 'score' format: '{config['score']}'. "
        f"Expected format: 'min/max metric_name'"
    )
    mnt, _ = score_parts
    assert mnt in ["min", "max"], (
        f"Invalid score direction: '{mnt}'. Must be 'min' or 'max'."
    )

    assert isinstance(config["tuned_parameters"], list) and len(config["tuned_parameters"]) > 0, \
        "'tuned_parameters' must be a non-empty list"


def _validate_object_section(config, section_name):
    section = config[section_name]
    for key in REQUIRED_OBJ_KEYS:
        assert key in section, \
            f"Section '{section_name}' missing required key: '{key}'"
