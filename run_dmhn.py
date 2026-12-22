#!/usr/bin/env python3
"""Fit a dropout MHN, sample its posterior and save the results and figures."""

import argparse
import sys
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("csv", type=Path, help="Binary CSV with one row per observed patient")
    p.add_argument("--dropout-count", required=True, type=int, help="Number of dropouts")
    p.add_argument("--output", type=Path, default=Path("dmhn-results"), help="New or empty folder")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    fit = p.add_mutually_exclusive_group()
    fit.add_argument("--folds", type=int, default=5, help="Cross-validation folds")
    fit.add_argument("--lambda", dest="lam", type=float, help="Fixed penalty strength, skips cross-validation")
    p.add_argument("--chains", type=int, default=4, help="Number of MALA chains")
    p.add_argument("--warmup", type=int, default=10000, help="Warmup steps per chain")
    p.add_argument("--draws", type=int, default=100000, help="Retained draws per chain")
    p.add_argument("--thin", type=int, default=5, help="MALA steps per retained draw")
    p.add_argument("--interval", type=float, default=0.90, help="Central credible interval mass")
    p.add_argument("--dpi", type=int, default=300, help="PNG resolution")
    p.add_argument("--gif-dpi", type=int, default=96, help="GIF resolution")
    p.add_argument("--fps", type=float, default=30, help="GIF frames per second")
    p.add_argument("--duration", type=float, default=10, help="GIF duration in seconds")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    out = args.output
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        p.error(f"Choose a new or empty output folder. {out} is already in use.")
    if not args.csv.is_file():
        p.error(f"Cannot find {args.csv}.")
    if min(args.chains, args.draws, args.thin, args.dpi, args.gif_dpi) < 1 or args.warmup < 0:
        p.error("Chains, draws, thinning and resolution must be positive. Warmup may be zero.")
    if not 0 < args.interval < 1:
        p.error("--interval must be strictly between 0 and 1.")

    try:
        import matplotlib

        matplotlib.use("Agg")
        from mhn.dmhn.animation import _timing
        from mhn.dmhn.cli import fit_model, sample, save_summary
        from plot_dmhn import save_plot
    except ImportError as exc:
        p.exit(2, f"Import failed ({exc}). Check the installation in README.md.\n")

    try:
        # Check the GIF timing before starting a potentially long run.
        frames = _timing(args.fps, args.duration)[2]
        if frames > args.chains * args.draws:
            p.error(f"The GIF needs {frames} draws. Increase --draws or reduce --fps or --duration.")

        opt = fit_model(args)
        model = opt.get_result()
        save_plot("matrix", model, out / "parameters.png", dpi=args.dpi)
        posterior = sample(opt, args)
        passed = save_summary(model, args, posterior, interval=args.interval)
        if not passed:
            print("Warning: MALA convergence checks failed. See run_summary.json.", flush=True)

        print("Saving posterior figures...", flush=True)
        save_plot(
            "intervals",
            model,
            out / "posterior_intervals.png",
            posterior=posterior,
            interval=args.interval,
            dpi=args.dpi,
        )
        gif = out / "posterior_hypercube.gif"
        posterior.animate_hypercube(
            opt.data,
            gif,
            fps=args.fps,
            duration=args.duration,
            dpi=args.gif_dpi,
            random_state=args.seed,
            layout_seed=args.seed,
            show_progress=sys.stdout.isatty(),
        )
        # Use the same projection and edge order for the MAP and posterior plots.
        save_plot(
            "hypercube",
            model,
            out / "hypercube.png",
            data=opt.data,
            layout_from=gif.with_suffix(".meta.json"),
            dpi=args.dpi,
        )
    except (ValueError, OSError, RuntimeError, FloatingPointError) as exc:
        p.exit(2, f"dMHN analysis failed. {exc}\n")

    print(f"Results saved in {out.resolve()}")
    return 0


if __name__ == "__main__":
    import warnings

    # Keep command-line warnings on one line. The library uses Python's normal warning format.
    warnings.formatwarning = lambda message, category, *args: f"{category.__name__}: {message}\n"
    raise SystemExit(main())
