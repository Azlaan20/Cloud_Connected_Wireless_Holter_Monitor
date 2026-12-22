"""Command line: `holter-ecg train` and `holter-ecg predict`."""

import argparse
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="holter-ecg", description="Sort ECG heartbeats into normal and abnormal.")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train both models, test them and save the results")
    train.add_argument("--data", default="data", help="folder with the two ptbdb files")
    train.add_argument("--results", default="results", help="folder for scores and figures")
    train.add_argument("--model", default="model", help="folder for the trained network")
    train.add_argument("--epochs", type=int, default=60, help="upper limit, training usually stops earlier")
    train.add_argument("--seed", type=int, default=42)

    predict = commands.add_parser("predict", help="score heartbeats from a CSV file (187 samples per row, no label)")
    predict.add_argument("file")
    predict.add_argument("--model", default="model")

    options = parser.parse_args(arguments)

    import numpy as np

    from . import experiment

    if options.command == "train":
        from .data import load_beats
        from .plots import save_figures

        beats, y = load_beats(options.data)
        settings = experiment.Settings(seed=options.seed, epochs=options.epochs)
        run, results = experiment.run_all(beats, y, settings, verbose=2)
        experiment.save_model(run, options.model)
        experiment.write_json(results, f"{options.results}/results.json")
        save_figures(run, options.results)
        for split, content in results.items():
            for name in ("neural_network", "random_forest"):
                parts = " ".join(f"{side} {content[name][side]['balanced_accuracy']:.3f}" for side in ("train", "test"))
                print(f"{split:12s} {name:15s} balanced accuracy: {parts}")
    else:
        beats = np.loadtxt(options.file, delimiter=",", ndmin=2)
        for value in experiment.predict(beats, options.model):
            print(f"{value:.4f} {'abnormal' if value >= 0.5 else 'normal'}")


if __name__ == "__main__":
    main()
