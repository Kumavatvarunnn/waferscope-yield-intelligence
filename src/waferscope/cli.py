"""Command line entry point."""

from __future__ import annotations

import argparse
from pathlib import Path


def _print_scores(report: dict) -> None:
    test = report["test"]
    low, high = test["macro_f1_ci95"]
    print(f"[{report['provenance']}] {report['dataset']}")
    print("cross-validated macro-F1:")
    for name, score in report["cv_macro_f1"].items():
        print(f"  {name:22s} {score:.3f}")
    print(f"selected: {report['selected_model']}")
    print(
        f"held-out lots: macro-F1 {test['macro_f1']:.3f} (95% CI {low:.3f}-{high:.3f}), "
        f"accuracy {test['accuracy']:.3f}, n={test['n_wafers']}"
    )
    for name, m in test["per_class"].items():
        print(
            f"  {name:10s} P {m['precision']:.3f}  R {m['recall']:.3f}  "
            f"F1 {m['f1']:.3f}  n={m['support']}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="waferscope", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    app = sub.add_parser("app", help="start the web app")
    app.add_argument("--host", default="127.0.0.1")
    app.add_argument("--port", type=int, default=8050)
    sub.add_parser("experiment-synthetic", help="train and evaluate on synthetic wafers")
    prep = sub.add_parser("prepare-wm811k", help="validate and convert a downloaded LSWMD.pkl")
    prep.add_argument("source", type=Path)
    sub.add_parser("experiment-wm811k", help="train and evaluate on prepared WM-811K data")
    args = parser.parse_args(argv)

    if args.command == "app":
        from waferscope.app.main import create_app

        create_app().run(host=args.host, port=args.port, debug=False)
        return
    from waferscope import pipeline

    if args.command == "experiment-synthetic":
        _print_scores(pipeline.run_synthetic_experiment())
    elif args.command == "prepare-wm811k":
        for key, value in pipeline.prepare_wm811k(args.source).items():
            print(f"{key}: {value}")
    else:
        report = pipeline.run_wm811k_experiment()
        _print_scores(report)
        print(f"random wafer split macro-F1: {report['random_wafer_split']['macro_f1']:.3f}")
        print(f"published split macro-F1:    {report['published_split']['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
