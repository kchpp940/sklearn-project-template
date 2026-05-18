from abc import abstractmethod
from models import methods_dict
from sklearn.pipeline import FeatureUnion


class BaseModel():

    @abstractmethod
    def created_model(self):
        '''should return created model'''
        return NotImplementedError

    @staticmethod
    def _is_union_step(step_name, unions):
        return step_name in unions

    @staticmethod
    def _resolve_component(model_name):
        return methods_dict.get(model_name)

    @staticmethod
    def _instantiate_component(component):
        if isinstance(component, type):
            return component()
        return component

    def _make_single_step(self, model_name):
        component = self._resolve_component(model_name)
        if component is None:
            return (model_name, None)
        instance = self._instantiate_component(component)
        return (model_name, instance)

    def _build_union(self, union_name, union_components):
        transformer_list = []
        for sub_step_name in union_components:
            step = self._make_single_step(sub_step_name)
            if step[1] is not None:
                transformer_list.append(step)
        if not transformer_list:
            return (union_name, None)
        return (union_name, FeatureUnion(transformer_list))

    def create_pipeline_steps(self, pipeline, unions):
        steps = []
        for step_name in pipeline:
            if self._is_union_step(step_name, unions):
                step = self._build_union(step_name, unions[step_name])
            else:
                step = self._make_single_step(step_name)
            steps.append(step)
        return steps

    def change_step(self, model_name, model_instance, steps):
        for idx in range(len((steps))):
            if steps[idx][0] == model_name:
                steps[idx][1] = model_instance
                break
        return steps



