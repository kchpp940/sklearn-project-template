import numpy as np
import csv
import os
import json
from datetime import datetime
from pathlib import Path
from collections import OrderedDict


def read_csv(data_path):
    with open(data_path, mode='r') as csv_file:
        csv_reader = csv.reader(csv_file)

        data_list = []
        line_count = 0
        for row in csv_reader:
            line_count += 1
            data_list.append(row)
        print(f'Processed {line_count} lines.')
    return data_list

def read_json(fname):
    fname = Path(fname)
    with fname.open('rt') as handle:
        return json.load(handle, object_hook=OrderedDict)

def write_json(content, fname):
    fname = Path(fname)
    with fname.open('wt') as handle:
        json.dump(content, handle, indent=4, sort_keys=False)


_run_summary_store = {}


def init_run_summary(save_dir):
    save_dir = Path(save_dir)
    run_id = save_dir.name
    _run_summary_store[str(save_dir)] = {
        'run_id': run_id,
        'created_at': datetime.now().isoformat(),
        'visualizations': []
    }


def save_text_report(save_dir, content, name_txt):
    save_path = Path(save_dir) / name_txt
    with open(save_path, 'w') as f:
        f.write(content)


def save_visualization(save_dir, plot_func, name, description):
    save_path = Path(save_dir) / name
    plot_func(str(save_path))
    summary = _run_summary_store.get(str(Path(save_dir)), {})
    summary.setdefault('visualizations', []).append({
        'name': name,
        'path': str(save_path),
        'description': description
    })


def finalize_run(save_dir):
    save_dir = Path(save_dir)
    summary = _run_summary_store.get(str(save_dir), {})
    summary['completed_at'] = datetime.now().isoformat()
    summary_path = save_dir / 'run_summary.json'
    write_json(summary, str(summary_path))
    return summary_path



