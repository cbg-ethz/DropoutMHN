"""Command-line fitting and result files shared with run_dmhn.py."""

import argparse
import json
import math
import warnings
from pathlib import Path

from . import dMHNOptimizer
from .mcmc import ConvergenceWarning, _convergence_report
from .model import _json


def fit_model(args, *, lambdas=None, maxit=5000, starts=1):
    """Fit the MAP model and save the model, parameters and any CV scores."""
    opt = dMHNOptimizer().load_data_from_csv(args.csv, dropout_count=args.dropout_count)
    opt.set_penalty("symsparse")
    if args.lam is None:
        print(f"Selecting lambda by {args.folds}-fold cross-validation...", flush=True)
    model = opt.train(
        lam=args.lam,
        seed=args.seed,
        maxit=maxit,
        n_starts=starts,
        cv_kwargs={"lambda_vector": lambdas, "nfolds": args.folds, "seed": args.seed, "maxit": maxit},
    )
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if opt.cv_result_ is not None:
        opt.cv_result_.save(out / "cross_validation.csv")
    model.save(out / "model.json")
    model.save(out / "log_parameters.csv")
    model.parameter_matrix(logarithmic=False).to_csv(out / "rate_parameters.csv")
    print(f"Fitted MAP model with lambda = {model.meta['lambda']:.6g}", flush=True)
    return opt


def sample(opt, args, *, step_size=0.01):
    """Save the chains before calculating summaries or rendering plots."""
    posterior = opt.sample_posterior(
        chains=args.chains,
        warmup=args.warmup,
        draws=args.draws,
        thin=args.thin,
        seed=args.seed,
        step_size=step_size,
        show_progress=True,
        check_diagnostics=False,
    )
    posterior.save(args.output / "posterior.npz")
    return posterior


def save_summary(model, args, posterior=None, *, interval=0.90):
    """Write model and sampling settings, plus per-parameter diagnostics if available."""
    meta = model.meta
    n, d = meta["n_observed"], meta["dropout_count"]
    report = {
        "n_observed": n,
        "dropout_count": d,
        "empirical_dropout_fraction": d / (n + d),
        "fitted_dropout_probability": model.dropout_probability,
        "log_delta0": model.log_delta0,
        "dropout_base_rate": model.dropout_base_rate,
        "penalty": meta["penalty"],
        "lambda": meta["lambda"],
        "alpha": meta["alpha"],
        "seed": args.seed,
        "folds": meta.get("cv", {}).get("nfolds"),
    }
    if posterior is not None:
        info = posterior.metadata
        report.update({k: info[k] for k in ("seed", "chains", "warmup", "draws", "thin", "target_accept")})
        report["interval"] = interval
        report["step_sizes"] = [c["step_size"] for c in info["chain_info"]]
        report["acceptance_rates"] = [c["acceptance_rate"] for c in info["chain_info"]]
        print("Checking convergence...", flush=True)
        summary = posterior.summary(interval=interval)
        summary.to_csv(args.output / "posterior_summary.csv")
        checks = _convergence_report(summary)
        # A short run or a single chain can leave some diagnostics undefined.
        report["mala_diagnostics"] = {k: v if math.isfinite(v) else None for k, v in checks.items()}

    (args.output / "run_summary.json").write_text(
        json.dumps(report, indent=2, default=_json, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report["mala_diagnostics"]["passed"] if posterior is not None else None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fit a dropout MHN from a binary CSV and a dropout count.")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--dropout-count", required=True, type=int)
    parser.add_argument("--output", type=Path, default=Path("dmhn-results"))
    parser.add_argument("--lambda", dest="lam", type=float, help="Fixed penalty strength, skips cross-validation")
    parser.add_argument("--lambdas", nargs="+", type=float, help="Cross-validation grid")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--maxit", type=int, default=5000)
    parser.add_argument("--starts", type=int, default=1)
    parser.add_argument("--mala", action="store_true", help="Sample the posterior")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=3000)
    parser.add_argument("--thin", type=int, default=10)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--step-size", type=float, default=0.01)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing results")
    args = parser.parse_args(argv)
    out = args.output
    if out.exists() and (not out.is_dir() or (any(out.iterdir()) and not args.overwrite)):
        parser.error("Choose an empty output folder or use --overwrite.")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save_figure(fig, name):
        fig.savefig(out / f"{name}.png", dpi=180)
        plt.close(fig)

    opt = fit_model(args, lambdas=args.lambdas, maxit=args.maxit, starts=args.starts)
    model = opt.get_result()
    if opt.cv_result_ is not None:
        folds = json.dumps(opt.cv_result_.folds, indent=2, default=_json)
        (out / "cv_folds.json").write_text(folds + "\n", encoding="utf-8")
    model.most_likely_sequences(opt.data).to_csv(out / "most_likely_sequences.csv", index=False)
    images = model.plot(logarithmic=False)
    save_figure(images[0].axes.figure, "parameters")
    ax = model.plot_order_tree(
        states=opt.data, min_number_of_occurrence=1, max_event_num=model.n_events, legend=True
    )
    save_figure(ax.figure, "mutation_orders")

    posterior = sample(opt, args, step_size=args.step_size) if args.mala else None
    passed = save_summary(model, args, posterior)
    if posterior is not None:
        if not passed:
            warnings.warn("MALA convergence checks failed. See run_summary.json.", ConvergenceWarning)
        for name, plot in [
            ("posterior_intervals", posterior.plot_parameter_intervals),
            ("posterior_dispersion", posterior.plot_parameter_dispersion),
            ("dropout_base_posterior", posterior.plot_dropout_base),
            ("dropout_base_trace", posterior.plot_trace),
        ]:
            fig, _ = plot()
            if not passed:
                title = fig._suptitle.get_text() if fig._suptitle is not None else "dMHN posterior"
                fig.suptitle(title + "\nConvergence checks failed")
            save_figure(fig, name)
    print(f"Results saved in {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
