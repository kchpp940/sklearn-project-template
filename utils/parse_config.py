import os
import logging
from pathlib import Path
from functools import reduce
from operator import getitem
from datetime import datetime
from utils import read_json, write_json
from utils.config_schema import validate_config
from utils.object_builder import init_obj as _builder_init_obj
from utils.object_builder import init_ftn as _builder_init_ftn
from utils.object_builder import import_module as _builder_import_module


class ConfigParser:
    def __init__(self, config, modification=None, run_id=None):
        self._config = _update_config(config, modification)

        validate_config(self._config)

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
        for opt in options:
            args.add_argument(*opt.flags, default=None, type=opt.type)
        if not isinstance(args, tuple):
            args = args.parse_args()

        msg_no_cfg = "Configuration file need to be specified. Add '-c config.json', for example."
        assert args.config is not None, msg_no_cfg
        cfg_fname = Path(args.config)

        config = read_json(cfg_fname)

        modification = {opt.target: getattr(args, _get_opt_name(opt.flags)) for opt in options}
        return cls(config, modification)

    def init_obj(self, name, module, *args, **kwargs):
        return _builder_init_obj(self[name], module, *args, **kwargs)

    def init_ftn(self, name, module, *args, **kwargs):
        return _builder_init_ftn(self[name], module, *args, **kwargs)

    def import_module(self, name, module):
        return _builder_import_module(self[name], module)

    def __getitem__(self, name):
        return self.config[name]

    def __contains__(self, name):
        return name in self.config

    @property
    def config(self):
        return self._config

    @property
    def save_dir(self):
        return self._save_dir

    @property
    def debug(self):
        return self._debug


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
    keys = keys.split(';')
    _get_by_path(tree, keys[:-1])[keys[-1]] = value


def _get_by_path(tree, keys):
    return reduce(getitem, keys, tree)
