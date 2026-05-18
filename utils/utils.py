import numpy as np
import csv
import os
import json
import difflib
from pathlib import Path
from collections import OrderedDict


def validate_pipeline_params(pipeline, tuned_parameters, config_name=""):
    """
    Validate that all parameter keys in tuned_parameters exist in the pipeline.
    Raises ValueError with helpful suggestions if any keys are invalid.
    """
    if not tuned_parameters:
        return
    
    available_params = set(pipeline.get_params().keys())
    errors = []
    
    for param_group in tuned_parameters:
        for param_key in param_group.keys():
            if param_key not in available_params:
                suggestions = difflib.get_close_matches(param_key, available_params, n=5, cutoff=0.6)
                suggestion_str = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
                
                parts = param_key.split('__')
                errors.append(
                    f"  - '{param_key}' is not a valid parameter{suggestion_str}\n"
                    f"    Path breakdown: {' -> '.join(parts)}"
                )
    
    if errors:
        config_str = f" in '{config_name}'" if config_name else ""
        error_msg = (
            f"\n{'='*70}\n"
            f"ERROR: Invalid parameter keys found{config_str}!\n"
            f"{'='*70}\n"
            f"The following parameters do not exist in the pipeline:\n"
            + "\n".join(errors) +
            f"\n\nAvailable parameter prefixes:\n"
            f"  {_get_param_prefixes(available_params)}\n"
            f"\nHint: Check your config for typos or incorrect parameter paths.\n"
            f"{'='*70}\n"
        )
        raise ValueError(error_msg)


def _get_param_prefixes(params):
    """Get unique first-level prefixes from parameter keys."""
    prefixes = set()
    for p in params:
        parts = p.split('__')
        if len(parts) > 1:
            prefixes.add(parts[0])
    return ", ".join(sorted(prefixes))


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



