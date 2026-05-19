import argparse
import collections
from utils import ConfigParser
from services import train, predict, summarize_run


CustomArgs = collections.namedtuple('CustomArgs', 'flags type target')
TRAIN_OPTIONS = [
    CustomArgs(['-cv', '--cross_validation'], type=int, target='cross_validation;args;n_repeats'),
]


def _get_opt_name(flags):
    for flg in flags:
        if flg.startswith('--'):
            return flg.replace('--', '')
    return flags[0].replace('--', '')


def main(config):
    train(config)


if __name__ == '__main__':
    args = argparse.ArgumentParser(description='Sklearn Template')
    args.add_argument('-c', '--config', default=None, type=str,
                      help='config file path (default: None)')

    options = TRAIN_OPTIONS
    config = ConfigParser.from_args(args, options)
    main(config)
