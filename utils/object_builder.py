from functools import partial


def init_obj(spec, module, *args, **kwargs):
    module_name = spec['type']
    module_args = dict(spec['args'])
    assert all([k not in module_args for k in kwargs]), \
        'Overwriting kwargs given in config file is not allowed'
    module_args.update(kwargs)
    return getattr(module, module_name)(*args, **module_args)


def init_ftn(spec, module, *args, **kwargs):
    module_name = spec['type']
    module_args = dict(spec['args'])
    assert all([k not in module_args for k in kwargs]), \
        'Overwriting kwargs given in config file is not allowed'
    module_args.update(kwargs)
    return partial(getattr(module, module_name), *args, **module_args)


def import_module(name, module):
    return getattr(module, name)


def build_data_loader(runtime_params, data_loaders_module, training=True):
    return init_obj(
        runtime_params.data_loader_spec,
        data_loaders_module,
        training=training
    )


def build_model(runtime_params, models_module):
    return init_obj(
        runtime_params.model_spec,
        models_module
    ).created_model()


def build_cross_validation(runtime_params, model_selection_module):
    return init_obj(
        runtime_params.cross_val_spec,
        model_selection_module
    )


def build_search_method(runtime_params, model):
    sp = runtime_params.search_params
    search_method_args = dict(runtime_params.search_method_spec['args'])
    search_method_args.update({
        'estimator': model,
        'scoring': runtime_params.scoring,
        'cv': build_cross_validation(runtime_params, sp.search_lib),
        sp.param_arg_name: sp.processed_params,
    })
    return getattr(sp.search_lib, sp.search_type)(**search_method_args)


def build_optimizer(runtime_params, optimizers_module, model, data_loader, search_method, config):
    OptimizerClass = import_module(runtime_params.optimizer_name, optimizers_module)
    return OptimizerClass(
        model=model,
        data_loader=data_loader,
        search_method=search_method,
        scoring=runtime_params.scoring,
        mnt=runtime_params.mnt,
        config=config
    )
