"""Run all post-experiment analysis: prediction metrics → manifold geometry → cognitive models."""
import argparse
from analysis.plotter import set_mpl
from analysis.plot_pred import main as plot_pred
from analysis.geometry import main as geometry
from analysis.cog_icl import main as cog_icl

def main(model: str, dataset: str):
    plot_pred(model, dataset)
    geometry(model, dataset)
    cog_icl(model, dataset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3_4b")
    parser.add_argument("--dataset", default="commonsense")
    args = parser.parse_args()
    main(args.model, args.dataset)
