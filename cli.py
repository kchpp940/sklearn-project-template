#!/usr/bin/env python
import argparse
import collections
from pathlib import Path

from utils import ConfigParser, read_json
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


def cmd_train(args):
    cfg_fname = Path(args.config)
    config_dict = read_json(cfg_fname)
    modification = {opt.target: getattr(args, _get_opt_name(opt.flags)) for opt in TRAIN_OPTIONS}
    config = ConfigParser(config_dict, modification)
    train(config)
    print(f"\nTraining completed. Results saved to: {config.save_dir}")


def cmd_predict(args):
    output_path = predict(
        run_dir=args.run_dir,
        output_path=args.output,
        with_probability=args.probability
    )
    print(f"Predictions saved to: {output_path}")


def cmd_summarize_run(args):
    output_path = summarize_run(
        run_dir=args.run_dir,
        output_path=args.output
    )
    if output_path:
        print(f"Summary saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Sklearn Project Template CLI')
    subparsers = parser.add_subparsers(dest='command', required=True)

    parser_train = subparsers.add_parser('train', help='Train a model with a config file')
    parser_train.add_argument('-c', '--config', required=True, type=str,
                              help='config file path')
    for opt in TRAIN_OPTIONS:
        parser_train.add_argument(*opt.flags, default=None, type=opt.type)

    parser_predict = subparsers.add_parser('predict', help='Run prediction using a trained model')
    parser_predict.add_argument('-r', '--run-dir', required=True, type=str,
                                help='path to the run directory containing model.pkl and config.json')
    parser_predict.add_argument('-o', '--output', default=None, type=str,
                                help='output file path for predictions (default: predict_result.json in run_dir)')
    parser_predict.add_argument('--probability', action='store_true',
                                help='output prediction probabilities if model supports it')

    parser_summary = subparsers.add_parser('summarize-run', help='Summarize a completed training run')
    parser_summary.add_argument('-r', '--run-dir', required=True, type=str,
                                help='path to the run directory')
    parser_summary.add_argument('-o', '--output', default=None, type=str,
                                help='output file path for summary (default: stdout)')

    args = parser.parse_args()

    if args.command == 'train':
        cmd_train(args)
    elif args.command == 'predict':
        cmd_predict(args)
    elif args.command == 'summarize-run':
        cmd_summarize_run(args)


if __name__ == '__main__':
    main()
