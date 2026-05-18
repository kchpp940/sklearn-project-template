import os
import glob
import argparse
import collections
from utils import ConfigParser, read_json
from utils.runtime_params import RuntimeParams
from utils.object_builder import (
    build_data_loader,
    build_model,
    build_search_method,
    build_optimizer,
)
import data_loaders.data_loaders as data_loaders_
import models.models as models_
import optimizers.optimizers as optimizers_


def main(config, runtime_params):
    data_loader = build_data_loader(runtime_params, data_loaders_, training=True)
    model = build_model(runtime_params, models_)
    search_method = build_search_method(runtime_params, model)

    optim = build_optimizer(
        runtime_params, optimizers_, model, data_loader, search_method, config
    )
    optim.optimize()

    if runtime_params.test_model:
        data_loader = build_data_loader(runtime_params, data_loaders_, training=False)
        X_test, y_test = data_loader.get_data()
        model = optim.load_model()
        y_pred = model.predict(X_test)
        test_report = optim.create_test_report(y_test, y_pred)
        optim.save_report(test_report, 'report_test.txt')


if __name__ == '__main__':
    args = argparse.ArgumentParser(description='Sklearn Template')
    args.add_argument('-c', '--config', default=None, type=str,
                      help='config file path (default: None)')

    CustomArgs = collections.namedtuple('CustomArgs', 'flags type target')
    options = [
        CustomArgs(['-cv', '--cross_validation'], type=int, target='cross_validation;args;n_repeats'),
    ]
    config = ConfigParser.from_args(args, options)

    runtime_params = RuntimeParams(config)

    main(config, runtime_params)
