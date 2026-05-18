import re
import importlib
import inspect
from typing import Any, Dict, List, Set


CONFIG_SCHEMA = {
    'required_fields': {
        'name': str,
        'model': dict,
        'tuned_parameters': list,
        'optimizer': str,
        'search_method': dict,
        'cross_validation': dict,
        'data_loader': dict,
        'score': str,
        'save_dir': str,
    },
    'optional_fields': {
        'test_model': bool,
        'debug': bool,
    },
    'nested_objects': {
        'model': {
            'required': {'type': str, 'args': dict},
            'optional': {}
        },
        'search_method': {
            'required': {'type': str, 'args': dict},
            'optional': {}
        },
        'cross_validation': {
            'required': {'type': str, 'args': dict},
            'optional': {}
        },
        'data_loader': {
            'required': {'type': str, 'args': dict},
            'optional': {}
        },
    },
}


SUPPORTED_SEARCH_METHODS = {
    'GridSearchCV': 'sklearn.model_selection',
    'RandomizedSearchCV': 'sklearn.model_selection',
    'HalvingGridSearchCV': 'sklearn.model_selection',
    'HalvingRandomSearchCV': 'sklearn.model_selection',
    'BayesSearchCV': 'skopt',
}


class ConfigValidationError(Exception):
    def __init__(self, errors: List[str]):
        self.errors = errors
        super().__init__(self._format_errors())

    def _format_errors(self) -> str:
        if len(self.errors) == 1:
            return f"配置校验失败: {self.errors[0]}"
        error_lines = "\n  - ".join(self.errors)
        return f"配置校验失败，发现 {len(self.errors)} 个错误:\n  - {error_lines}"


def _check_type(value: Any, expected_type: type, field_path: str) -> str:
    if expected_type == float and isinstance(value, int):
        return ""
    if not isinstance(value, expected_type):
        actual_type = type(value).__name__
        expected_name = expected_type.__name__
        return f"字段 '{field_path}' 类型错误: 期望 {expected_name}, 实际为 {actual_type}"
    return ""


def _validate_nested_object(
    config: Dict[str, Any],
    field_name: str,
    schema: Dict[str, Any],
    errors: List[str]
) -> None:
    obj = config.get(field_name)
    if obj is None:
        return

    for req_field, req_type in schema['required'].items():
        if req_field not in obj:
            errors.append(f"字段 '{field_name}.{req_field}' 缺失")
        else:
            err = _check_type(obj[req_field], req_type, f"{field_name}.{req_field}")
            if err:
                errors.append(err)

    for opt_field, opt_type in schema['optional'].items():
        if opt_field in obj:
            err = _check_type(obj[opt_field], opt_type, f"{field_name}.{opt_field}")
            if err:
                errors.append(err)


def _get_available_classes(module) -> Dict[str, type]:
    available = {}
    for name, obj in inspect.getmembers(module, inspect.isclass):
        if not name.startswith('_'):
            available[name] = obj
    return available


def _import_module(module_path: str) -> Any:
    try:
        return importlib.import_module(module_path)
    except Exception:
        return None


def _import_external_module(module_path: str, errors: List[str], context: str = "") -> Any:
    try:
        return importlib.import_module(module_path)
    except Exception as e:
        err_msg = str(e).split('\n')[0]
        if context:
            errors.append(f"依赖缺失: 无法导入 {context} 模块 '{module_path}': {err_msg}")
        else:
            errors.append(f"依赖缺失: 无法导入模块 '{module_path}': {err_msg}")
        return None


def _validate_data_loader(config: Dict[str, Any], errors: List[str]) -> None:
    data_loader_cfg = config.get('data_loader')
    if not data_loader_cfg or not isinstance(data_loader_cfg, dict):
        return

    type_name = data_loader_cfg.get('type')
    if not type_name:
        return

    module = _import_module('data_loaders.data_loaders')
    if module is None:
        return

    available_loaders = _get_available_classes(module)
    if type_name not in available_loaders:
        available_list = ", ".join(sorted(available_loaders.keys()))
        errors.append(
            f"data_loader.type '{type_name}' 不存在，可用的 data_loader: {available_list}"
        )


def _validate_model(config: Dict[str, Any], errors: List[str]) -> None:
    model_cfg = config.get('model')
    if not model_cfg or not isinstance(model_cfg, dict):
        return

    type_name = model_cfg.get('type')
    if not type_name:
        return

    models_module = _import_module('models.models')
    if models_module is not None:
        available_models = _get_available_classes(models_module)
        if type_name not in available_models:
            available_list = ", ".join(sorted(available_models.keys()))
            errors.append(
                f"model.type '{type_name}' 不存在，可用的 model: {available_list}"
            )

    model_args = model_cfg.get('args', {})
    pipeline = model_args.get('pipeline', [])
    unions = model_args.get('unions', {})

    if not isinstance(pipeline, list):
        errors.append("model.args.pipeline 必须是列表类型")
        return

    models_init = _import_module('models')
    if models_init is None:
        return

    if not hasattr(models_init, 'methods_dict'):
        return

    methods_dict = models_init.methods_dict
    available_components = set(methods_dict.keys())
    available_union_names = set(unions.keys())

    for component_name in pipeline:
        if component_name not in available_components and component_name not in available_union_names:
            available_list = ", ".join(sorted(available_components))
            errors.append(
                f"pipeline 组件 '{component_name}' 不存在，可用组件: {available_list}"
            )

    for union_name, union_components in unions.items():
        if not isinstance(union_components, list):
            errors.append(f"unions.{union_name} 必须是列表类型")
            continue
        for comp in union_components:
            if comp not in available_components:
                available_list = ", ".join(sorted(available_components))
                errors.append(
                    f"unions.{union_name} 中的组件 '{comp}' 不存在，可用组件: {available_list}"
                )


def _validate_search_method(config: Dict[str, Any], errors: List[str]) -> None:
    search_cfg = config.get('search_method')
    if not search_cfg or not isinstance(search_cfg, dict):
        return

    type_name = search_cfg.get('type')
    if not type_name:
        return

    if type_name not in SUPPORTED_SEARCH_METHODS:
        available_list = ", ".join(sorted(SUPPORTED_SEARCH_METHODS.keys()))
        errors.append(
            f"search_method.type '{type_name}' 不支持，可用的搜索方法: {available_list}"
        )
        return

    module_path = SUPPORTED_SEARCH_METHODS[type_name]
    module = _import_external_module(module_path, errors, f'search_method.{type_name}')
    if module is not None and not hasattr(module, type_name):
        errors.append(
            f"search_method.type '{type_name}' 在模块 {module_path} 中不存在"
        )


def _validate_cross_validation(config: Dict[str, Any], errors: List[str]) -> None:
    cv_cfg = config.get('cross_validation')
    if not cv_cfg or not isinstance(cv_cfg, dict):
        return

    type_name = cv_cfg.get('type')
    if not type_name:
        return

    cv_module = _import_external_module('sklearn.model_selection', errors, 'cross_validation')
    if cv_module is None:
        return

    available_cv = _get_available_classes(cv_module)
    if type_name not in available_cv:
        likely_cv = [name for name in available_cv if name.endswith('CV')]
        available_list = ", ".join(sorted(likely_cv))
        errors.append(
            f"cross_validation.type '{type_name}' 不存在，常用的交叉验证类: {available_list}"
        )


def _build_pipeline_for_validation(config: Dict[str, Any], errors: List[str]):
    models_init = _import_module('models')
    if models_init is None or not hasattr(models_init, 'methods_dict'):
        return None

    try:
        from sklearn.pipeline import Pipeline, FeatureUnion
    except ImportError as e:
        errors.append(f"无法导入 sklearn.pipeline: {str(e)}")
        return None

    methods_dict = models_init.methods_dict
    model_cfg = config.get('model', {})
    model_args = model_cfg.get('args', {})
    pipeline_names = model_args.get('pipeline', [])
    unions = model_args.get('unions', {})

    steps = []
    for step_name in pipeline_names:
        if step_name in methods_dict:
            comp_class = methods_dict[step_name]
            if inspect.isclass(comp_class):
                try:
                    steps.append((step_name, comp_class()))
                except Exception as e:
                    errors.append(f"无法实例化 pipeline 组件 '{step_name}': {str(e)}")
                    return None
            else:
                steps.append((step_name, comp_class))
        elif step_name in unions:
            union_steps = []
            for comp_name in unions[step_name]:
                if comp_name in methods_dict:
                    comp_class = methods_dict[comp_name]
                    if inspect.isclass(comp_class):
                        try:
                            union_steps.append((comp_name, comp_class()))
                        except Exception as e:
                            errors.append(f"无法实例化 union 组件 '{comp_name}': {str(e)}")
                            return None
                    else:
                        union_steps.append((comp_name, comp_class))
            if union_steps:
                steps.append((step_name, FeatureUnion(union_steps)))

    if not steps:
        errors.append("pipeline 为空，无法构建用于校验")
        return None

    try:
        return Pipeline(steps=steps)
    except Exception as e:
        errors.append(f"构建 pipeline 失败: {str(e)}")
        return None


def _validate_tuned_parameters(config: Dict[str, Any], errors: List[str]) -> None:
    tuned_params = config.get('tuned_parameters')
    if tuned_params is None:
        return

    if not isinstance(tuned_params, list) or len(tuned_params) == 0:
        errors.append("tuned_parameters 必须是非空列表")
        return

    pipeline = _build_pipeline_for_validation(config, errors)
    if pipeline is None:
        return

    try:
        available_params = set(pipeline.get_params().keys())
    except Exception as e:
        errors.append(f"获取 pipeline 参数失败: {str(e)}")
        return

    for idx, param_dict in enumerate(tuned_params):
        if not isinstance(param_dict, dict):
            errors.append(f"tuned_parameters[{idx}] 必须是字典类型")
            continue

        for param_name in param_dict.keys():
            if param_name not in available_params:
                suggestions = []
                param_parts = param_name.split('__')
                if len(param_parts) > 1:
                    step_name = param_parts[0]
                    step_params = [p for p in available_params if p.startswith(step_name + '__')]
                    if step_params:
                        suggestions = sorted(step_params)[:5]
                if not suggestions:
                    suggestions = sorted(available_params)[:10]
                suggestion_str = ", ".join(suggestions) if suggestions else "无"
                errors.append(
                    f"tuned_parameters[{idx}] 参数 '{param_name}' 对 pipeline 无效。可用参数示例: {suggestion_str}"
                )


def _validate_score(config: Dict[str, Any], errors: List[str]) -> None:
    score_str = config.get('score')
    if not score_str or not isinstance(score_str, str):
        return

    parts = score_str.split()
    if len(parts) != 2:
        errors.append(
            f"score 格式错误: 期望 'max metric_name' 或 'min metric_name' 格式, 实际为 '{score_str}'"
        )
        return

    direction, metric_name = parts[0], parts[1]
    if direction not in ('max', 'min'):
        errors.append(
            f"score 方向 '{direction}' 必须是 'max' 或 'min'"
        )
        return

    metrics_module = _import_external_module('sklearn.metrics', errors, 'score')
    if metrics_module is None:
        return

    available_metrics = None
    if hasattr(metrics_module, 'get_scorer_names'):
        try:
            available_metrics = set(metrics_module.get_scorer_names())
        except Exception as e:
            errors.append(f"获取 sklearn 指标列表失败: {str(e)}")
            return
    if available_metrics is None and hasattr(metrics_module, 'SCORERS'):
        try:
            available_metrics = set(metrics_module.SCORERS.keys())
        except Exception as e:
            errors.append(f"获取 sklearn SCORERS 失败: {str(e)}")
            return

    if available_metrics is None:
        errors.append("无法获取 sklearn 支持的指标列表")
        return

    if metric_name not in available_metrics:
        similar = [m for m in available_metrics if metric_name.lower() in m.lower()]
        if similar:
            suggestion_str = ", ".join(similar[:5])
            errors.append(
                f"score 指标 '{metric_name}' 不存在。相似指标: {suggestion_str}"
            )
        else:
            available_str = ", ".join(sorted(available_metrics)[:20])
            errors.append(
                f"score 指标 '{metric_name}' 不存在。常用指标: {available_str}..."
            )


def validate_config(config: Dict[str, Any]) -> None:
    errors = []

    for field, expected_type in CONFIG_SCHEMA['required_fields'].items():
        if field not in config:
            errors.append(f"必填字段 '{field}' 缺失")
        else:
            err = _check_type(config[field], expected_type, field)
            if err:
                errors.append(err)

    for field, expected_type in CONFIG_SCHEMA['optional_fields'].items():
        if field in config:
            err = _check_type(config[field], expected_type, field)
            if err:
                errors.append(err)

    for nested_name, nested_schema in CONFIG_SCHEMA['nested_objects'].items():
        _validate_nested_object(config, nested_name, nested_schema, errors)

    _validate_data_loader(config, errors)
    _validate_model(config, errors)
    _validate_search_method(config, errors)
    _validate_cross_validation(config, errors)
    _validate_tuned_parameters(config, errors)
    _validate_score(config, errors)

    if errors:
        raise ConfigValidationError(errors)
