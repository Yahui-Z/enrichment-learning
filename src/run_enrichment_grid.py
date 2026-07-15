#!/usr/bin/env python3
"""Run the 9-configuration Enrichment grid."""

import argparse
from copy import deepcopy
import itertools
from pathlib import Path

import yaml

from enrichment import run_enrichment_method


VALUES = (0.0, 0.0001, 0.001)


def label(value):
    return f"{value:g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/element.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-id", type=int, help="Run one grid member (0--8); omit to run all serially")
    args = parser.parse_args()

    with args.config.open() as handle:
        base = yaml.safe_load(handle)
    if int(base.get("seed", -1)) != 42:
        raise ValueError("The manuscript Enrichment grid requires seed 42")

    grid = list(itertools.product(VALUES, VALUES))
    selected = list(enumerate(grid)) if args.task_id is None else [(args.task_id, grid[args.task_id])]
    for _, (aux_l1, aux_l2) in selected:
        config = deepcopy(base)
        config.update({
            "num_runs": 10,
            "seed": 42,
            "transform": "none",
            "variant": "rawage_parentpretrain_grid",
            "canonical_gene_rule": "first_annotation_only",
        })
        config["enrichment"].update({
            "l1": aux_l1,
            "l2": aux_l2,
        })
        name = "rawage_parentpretrain_aux_l1_%s_aux_l2_%s" % tuple(map(label, (aux_l1, aux_l2)))
        out = args.output / name
        if out.exists() and any(out.iterdir()):
            raise FileExistsError("Refusing to overwrite non-empty output: %s" % out)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'effective_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        run_enrichment_method(config, out)


if __name__ == "__main__":
    main()
