"""Run full pipeline: prep → neurofeedback → analysis."""
import copy
import argparse
from utils import load_lm, load_exp_cfg
from configs.settings import get_prep_dir, get_experiment_dir
from main_prep import run_prep
from neurofeedback import run_experiment
from run_analysis import main as analysis

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", default="commonsense")
    parser.add_argument("--exp_start", type=int, default=0)
    parser.add_argument("--exp_end", type=int, default=100)
    args = parser.parse_args()

    cfg = load_exp_cfg(args.model)
    model, tokenizer = load_lm(cfg.model_name)
    run_prep(model, tokenizer, copy.copy(cfg), args.dataset)

    prep_dir = get_prep_dir(cfg.model_name, args.dataset)
    save_dir = get_experiment_dir(cfg.model_name, cfg.model_name, args.dataset)
    run_experiment(model, tokenizer, cfg, cfg, prep_dir, save_dir, args.exp_start, args.exp_end)

    analysis(args.model, args.dataset)
