#!/usr/bin/env python3
"""Run the 12-configuration DNN grid."""

import argparse
import json
from copy import deepcopy
import itertools
from pathlib import Path
import pandas as pd

import yaml

from dnn import run_dnn_method


GRID = {
    "top_k": (200, 300, 500),
    "hidden_dim": (32, 48),
    "l2": (0.0001, 0.0005),
}


def combinations():
    keys = tuple(GRID)
    return [dict(zip(keys, values)) for values in itertools.product(*(GRID[k] for k in keys))]


def config_name(params):
    return ("topk{top_k}_h{hidden_dim}_l2{l2:g}_pat10".format(**params)
            .replace(".", "p"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/element.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-id", type=int, help="Run one grid member (0--11); omit to run all serially")
    args = parser.parse_args()

    with args.config.open() as handle:
        base = yaml.safe_load(handle)
    if int(base.get("seed", -1)) != 42:
        raise ValueError("The manuscript DNN grid requires seed 42")

    grid = combinations()
    selected = list(enumerate(grid)) if args.task_id is None else [(args.task_id, grid[args.task_id])]
    for task_id, params in selected:
        config = deepcopy(base)
        config["transform"] = "wu"
        config["num_runs"] = 10
        config["seed"] = 42
        config["dnn"].update(params)
        name = config_name(params)
        out = args.output / name
        if out.exists() and any(out.iterdir()):
            raise FileExistsError("Refusing to overwrite non-empty output: %s" % out)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'effective_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        metadata = {
            'task_id': task_id,
            'config_name': name,
            'parameters': params,
            'seed': 42,
            'num_runs': 10,
        }
        (out / 'grid_task_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        result = run_dnn_method(config, out)
        metrics = pd.DataFrame(result['all_metrics'])
        pd.DataFrame([{
            'config_name': name,
            'mean_validation_mse': metrics['val_mse'].mean(),
        }]).to_csv(out / 'grid_task_summary.csv', index=False)


if __name__ == "__main__":
    main()
