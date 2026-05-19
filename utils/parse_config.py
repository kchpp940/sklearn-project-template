import os
import logging
from pathlib import Path
from functools import reduce, partial
from operator import getitem
from datetime import datetime
from utils import read_json, write_json


def _deep_merge(base, override):
    if not isinstance(base, dict) or not isinstance(override, dict):
        return override
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _resolve_config_path(inherit_path, current_cfg_path, configs_root):
    candidate = configs_root / inherit_path
    if candidate.exists():
        return candidate.resolve()
    candidate = current_cfg_path.parent / inherit_path
    if candidate.exists():
        return candidate.resolve()
    return None


def _resolve_inheritance(config, cfg_path, visited=None):
    cfg_path = Path(cfg_path).resolve()
    if visited is None:
        visited = set()
    if str(cfg_path) in visited:
        raise ValueError(f"Circular inheritance detected involving: {cfg_path}")
    visited.add(str(cfg_path))
    if "_inherit" not in config:
        return config
    inherit_paths = config["_inherit"]
    if not isinstance(inherit_paths, list):
        inherit_paths = [inherit_paths]
    merged = {}
    configs_root = cfg_path.parent.parent
    for inherit_path in inherit_paths:
        inherit_file = _resolve_config_path(inherit_path, cfg_path, configs_root)
        if inherit_file is None:
            raise FileNotFoundError(
                f"Parent config not found: '{inherit_path}' (referenced from {cfg_path}). "
                f"Tried: {configs_root / inherit_path}, {cfg_path.parent / inherit_path}"
            )
        parent_config = read_json(inherit_file)
        parent_resolved = _resolve_inheritance(parent_config, inherit_file, visited.copy())
        merged = _deep_merge(merged, parent_resolved)
    config_copy = config.copy()
    del config_copy["_inherit"]
    merged = _deep_merge(merged, config_copy)
    return merged


def _load_config_with_inheritance(cfg_path):
    cfg_path = Path(cfg_path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    config = read_json(cfg_path)
    return _resolve_inheritance(config, cfg_path)


class ConfigParser:
    def __init__(self, config, modification=None, run_id=None, cfg_path=None):
        """
        class to parse configuration json file. Handles hyperparameters for training, initializations of modules, checkpoint saving
        and logging module.
        :param config: Dict containing configurations, hyperparameters for training. contents of `config.json` file for example.
        :param modification: Dict keychain:value, specifying position values to be replaced from config dict.
        :param run_id: Unique Identifier for training processes. Used to save checkpoints and training log. Timestamp is being used as default
        :param cfg_path: Path to the config file, used for resolving inheritance.
        """
        if cfg_path is not None:
            config = _resolve_inheritance(config, cfg_path)
        self._config = _update_config(config, modification)

        save_dir = Path(self.config['save_dir'])

        exper_name = self.config['name']
        if run_id is None:
            run_id = datetime.now().strftime(r'%m%d_%H%M%S')
        self._save_dir = save_dir / exper_name / run_id

        exist_ok = run_id == ''
        self.save_dir.mkdir(parents=True, exist_ok=exist_ok)

        write_json(self.config, self.save_dir / 'config.json')

        self._debug = self.config['debug']


    @classmethod
    def from_args(cls, args, options=''):
        """
        Initialize this class from some cli arguments. Used in train, test.
        """
        for opt in options:
            args.add_argument(*opt.flags, default=None, type=opt.type)
        if not isinstance(args, tuple):
            args = args.parse_args()

        msg_no_cfg = "Configuration file need to be specified. Add '-c config.json', for example."
        assert args.config is not None, msg_no_cfg
        cfg_fname = Path(args.config)

        config = read_json(cfg_fname)

        modification = {opt.target : getattr(args, _get_opt_name(opt.flags)) for opt in options}
        return cls(config, modification, cfg_path=cfg_fname)

    def init_obj(self, name, module, *args, **kwargs):
        """
        Finds a function handle with the name given as 'type' in config, and returns the
        instance initialized with corresponding arguments given.

        `object = config.init_obj('name', module, a, b=1)`
        is equivalent to
        `object = module.name(a, b=1)`
        """
        module_name = self[name]['type'] # can do because of __getitem__
        module_args = dict(self[name]['args'])
        assert all([k not in module_args for k in kwargs]), 'Overwriting kwargs given in config file is not allowed'
        module_args.update(kwargs)
        return getattr(module, module_name)(*args, **module_args)

    def init_ftn(self, name, module, *args, **kwargs):
        """
        Finds a function handle with the name given as 'type' in config, and returns the
        function with given arguments fixed with functools.partial.

        `function = config.init_ftn('name', module, a, b=1)`
        is equivalent to
        `function = lambda *args, **kwargs: module.name(a, *args, b=1, **kwargs)`.
        """
        module_name = self[name]['type']
        module_args = dict(self[name]['args'])
        assert all([k not in module_args for k in kwargs]), 'Overwriting kwargs given in config file is not allowed'
        module_args.update(kwargs)
        return partial(getattr(module, module_name), *args, **module_args)

    def import_module(self, name, module):
        name = self[name]
        return getattr(module, name)

    def __getitem__(self, name):
        """Access items like ordinary dict."""
        return self.config[name]

    # setting read-only attributes
    @property
    def config(self):
        return self._config

    @property
    def save_dir(self):
        return self._save_dir

    @property
    def debug(self):
        return self._debug

# helper functions to update config dict with custom cli options
def _update_config(config, modification):
    if modification is None:
        return config

    for k, v in modification.items():
        if v is not None:
            _set_by_path(config, k, v)
    return config

def _get_opt_name(flags):
    for flg in flags:
        if flg.startswith('--'):
            return flg.replace('--', '')
    return flags[0].replace('--', '')

def _set_by_path(tree, keys, value):
    """Set a value in a nested object in tree by sequence of keys."""
    keys = keys.split(';')
    _get_by_path(tree, keys[:-1])[keys[-1]] = value

def _get_by_path(tree, keys):
    """Access a nested object in tree by sequence of keys."""
    return reduce(getitem, keys, tree)
