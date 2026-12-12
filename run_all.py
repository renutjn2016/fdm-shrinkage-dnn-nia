"""Reproduce the full analysis: RSM, DNN ensemble, Sobol indices and the four optimisers.

Usage:
    python run_all.py            # full analysis (about 15 min on a laptop CPU)
    python run_all.py --quick    # reduced settings for a fast check (about 5 min)

Outputs are written to results/ (CSV tables, JSON summary and PNG figures).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from fdmopt import (RSM, DNNEnsemble, nested_loocv, learning_curves, box_cox_profile,  # noqa: E402
                    ALGORITHMS, iterations_to_converge, sobol_indices)
from fdmopt.rsm import loocv as rsm_loocv  # noqa: E402

LB = np.array([40.0, 200.0, 80.0])
UB = np.array([90.0, 500.0, 110.0])
CONFIRMATION = np.array([[54.89, 225.367, 80.381]])
CONFIRMATION_VS = 1.3241


def metrics(y, p):
    r = y - p
    return {"R2": 1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum(), "RMSE": np.sqrt((r ** 2).mean()),
            "MAE": np.abs(r).mean(), "MAPE": 100 * np.abs(r / y).mean()}


def main(quick=False):
    t0 = time.time()
    out = ROOT / "results"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(ROOT / "data" / "ccd_volume_shrinkage.csv")
    X = data[["PS", "IT", "BPT"]].to_numpy(float)
    y = data["VS"].to_numpy(float)
    centre = (data.PS == 65) & (data.IT == 350) & (data.BPT == 95)
    members = 3 if quick else 8
    n_runs = 5 if quick else 30
    summary = {}

    # ---- RSM ----
    rsm = RSM().fit(X, y)
    anova, fit_stats = rsm.anova(centre.to_numpy())
    anova.to_csv(out / "anova_coded.csv", index=False)
    rsm.coefficients().to_csv(out / "rsm_coded_coefficients.csv", header=["value"])
    summary["rsm_fit"] = fit_stats
    rsm_loo = rsm_loocv(X, y)
    print(f"RSM: R2 {fit_stats['R2']:.4f}, predicted R2 {fit_stats['R2_pred']:.4f}")

    # ---- DNN ensemble ----
    print("Training DNN ensemble with nested leave-one-out validation ...")
    dnn_loo, dnn_loo_sd, epochs = nested_loocv(X, y, n_members=members)
    dnn = DNNEnsemble(n_members=members).fit(X, y)
    dnn_fit = dnn.predict(X)
    summary["dnn_epochs_final"] = dnn.epochs
    summary["dnn_epochs_per_fold"] = epochs
    acc = {"RSM_train": metrics(y, rsm.predict(X)), "RSM_LOOCV": metrics(y, rsm_loo),
           "DNN_train": metrics(y, dnn_fit), "DNN_nested_LOOCV": metrics(y, dnn_loo)}
    pd.DataFrame(acc).T.to_csv(out / "model_accuracy.csv")
    pd.DataFrame({**data.to_dict("list"), "RSM_fit": rsm.predict(X), "RSM_LOO": rsm_loo, "DNN_fit": dnn_fit,
                  "DNN_LOO": dnn_loo, "DNN_LOO_sd": dnn_loo_sd}).to_csv(out / "predictions.csv", index=False)
    print(pd.DataFrame(acc).T.round(4))

    # ---- Sobol ----
    f_dnn, f_rsm = dnn.numpy_predictor(), rsm.predict
    sob = {}
    for name, f in [("DNN", f_dnn), ("RSM", f_rsm)]:
        s1, st = sobol_indices(f, LB, UB, n=5000 if quick else 20000)
        sob[f"{name}_S1"], sob[f"{name}_ST"] = s1, st
    pd.DataFrame(sob, index=["PS", "IT", "BPT"]).to_csv(out / "sobol_indices.csv")

    # ---- optimisers ----
    rows, curves = [], {}
    for sname, f in [("DNN", f_dnn), ("RSM", f_rsm)]:
        for aname, alg in ALGORITHMS.items():
            res, cv, t1 = [], [], time.time()
            for r in range(n_runs):
                xb, fb, c, _ = alg(f, LB, UB, np.random.default_rng(1000 + r))
                res.append([*xb, fb])
                cv.append(c)
            res, cv = np.array(res), np.array(cv)
            ib = np.argmin(res[:, 3])
            curves[(sname, aname)] = cv
            rows.append({"surrogate": sname, "algorithm": aname, "best_VS": res[ib, 3], "mean_VS": res[:, 3].mean(),
                         "sd_VS": res[:, 3].std(), "PS": res[ib, 0], "IT": res[ib, 1], "BPT": res[ib, 2],
                         "mean_iterations_to_converge": np.mean([iterations_to_converge(c) for c in cv]),
                         "time_per_run_s": (time.time() - t1) / n_runs})
    opt = pd.DataFrame(rows)
    opt.to_csv(out / "optimisation_results.csv", index=False)
    print(opt.round(5).to_string())

    m, s = dnn.predict(CONFIRMATION, return_std=True)
    summary["confirmation"] = {"measured": CONFIRMATION_VS, "RSM": float(f_rsm(CONFIRMATION)[0]),
                               "DNN_mean": float(m[0]), "DNN_sd": float(s[0])}

    # ---- figures ----
    fig, ax = plt.subplots(1, 2, figsize=(7, 3.2), sharey=True)
    for a, (pr, pd_, tt) in zip(ax, [(rsm.predict(X), dnn_fit, "Training"), (rsm_loo, dnn_loo, "Nested LOOCV")]):
        a.plot([1.2, 3.4], [1.2, 3.4], c="grey", lw=0.8)
        a.scatter(y, pr, marker="s", label="RSM")
        a.scatter(y, pd_, label="DNN ensemble")
        a.set_title(tt)
        a.set_xlabel("Measured VS (%)")
    ax[0].set_ylabel("Predicted VS (%)")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(out / "figures" / "predicted_vs_measured.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(7, 3.2))
    for a, sname in zip(ax, ["DNN", "RSM"]):
        for aname in ALGORITHMS:
            a.plot(np.arange(1, 26), curves[(sname, aname)][:, :25].mean(0), label=aname)
        a.set_title(f"{sname} surrogate")
        a.set_xlabel("Iteration")
        a.set_ylabel("Best predicted VS (%)")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(out / "figures" / "convergence.png", dpi=300)
    plt.close(fig)

    lam, lss = box_cox_profile(X, y)
    fig, ax = plt.subplots(figsize=(3.5, 3))
    ax.plot(lam, lss)
    ax.axvline(1, ls=":")
    ax.set_xlabel("Lambda")
    ax.set_ylabel("ln(residual SS)")
    fig.tight_layout()
    fig.savefig(out / "figures" / "box_cox.png", dpi=300)
    plt.close(fig)

    if not quick:
        ep, tr, va = learning_curves(X, y)
        fig, ax = plt.subplots(figsize=(3.5, 3))
        ax.semilogy(ep, tr, label="training")
        ax.semilogy(ep, va, label="held-out run")
        ax.axvline(dnn.epochs, ls=":")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE (%$^2$)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "figures" / "learning_curves.png", dpi=300)
        plt.close(fig)

    summary["runtime_s"] = time.time() - t0
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"Done in {summary['runtime_s']:.0f} s. Results in {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="reduced ensemble size and run count")
    main(p.parse_args().quick)
