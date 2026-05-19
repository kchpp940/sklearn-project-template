from pathlib import Path
from utils import read_json, ConfigParser


def _load_run_config(run_dir):
    config_path = Path(run_dir) / 'config.json'
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found in run directory: {config_path}")
    config_dict = read_json(config_path)
    return ConfigParser(config_dict, run_id='')


def summarize_run(run_dir, output_path=None):
    config = _load_run_config(run_dir)
    run_path = Path(run_dir)

    summary = {
        "run_dir": str(run_path),
        "experiment_name": config['name'],
        "model_type": config['model']['type'],
        "pipeline": config['model']['args'].get('pipeline', []),
        "optimizer": config['optimizer'],
        "search_method": config['search_method']['type'],
        "scoring": config['score'],
        "debug_mode": config['debug'],
    }

    train_report_path = run_path / 'report_train.txt'
    if train_report_path.exists():
        with open(train_report_path, 'r') as f:
            content = f.read()
            lines = content.strip().split('\n')
            best_line = None
            for line in lines:
                if line.strip().startswith('###   Best model'):
                    idx = lines.index(line)
                    if idx + 1 < len(lines):
                        best_line = lines[idx + 1].strip()
                    break
            summary["best_model"] = best_line

            first_result = None
            for line in lines:
                if '  +/-' in line and 'for' in line:
                    first_result = line.strip()
                    break
            summary["best_score"] = first_result

    test_report_path = run_path / 'report_test.txt'
    summary["test_report_available"] = test_report_path.exists()

    model_path = run_path / 'model.pkl'
    summary["model_exists"] = model_path.exists()

    output_lines = [
        "=" * 60,
        "Run Summary",
        "=" * 60,
        f"Experiment: {summary['experiment_name']}",
        f"Directory: {summary['run_dir']}",
        f"Model: {summary['model_type']}",
        f"Pipeline: {' -> '.join(summary['pipeline'])}",
        f"Optimizer: {summary['optimizer']}",
        f"Search Method: {summary['search_method']}",
        f"Scoring: {summary['scoring']}",
        f"Debug Mode: {summary['debug_mode']}",
        "-" * 60,
    ]

    if summary.get("best_model"):
        output_lines.extend([
            "Best Model:",
            summary["best_model"],
        ])
    if summary.get("best_score"):
        output_lines.extend([
            f"Best CV Score: {summary['best_score']}",
        ])
    output_lines.extend([
        f"Test Report: {summary['test_report_available']}",
        f"Model Saved: {summary['model_exists']}",
        "=" * 60,
    ])

    output_text = '\n'.join(output_lines)

    if output_path:
        output_file = Path(output_path)
        with open(output_file, 'w') as f:
            f.write(output_text)
        return output_file
    else:
        print(output_text)
        return None
