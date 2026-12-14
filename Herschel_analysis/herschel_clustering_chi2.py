"""
herschel_clustering_chi2.py -- effect of the clustering shift of xi-hat on
the Herschel count-model ranking
=======================================================================

Paper: Sect. 5.2 of the revised A&A version (the chi^2 ranges quoted for the
clustering shift) and App. F.3.
(Development name of this script: ldc_herschel_chi2.py.)

Purpose
-------
`Simulations/validation/clustering_bias_test.py` measures how source
clustering, with and without a flux-dependent bias, shifts the
declustered-peak xi-hat(u) relative to a Poisson sky
(`Simulations/results/clustering_bias_results.csv`, 25" beam).  The model
curves of Fig. 10 are Poisson.  This script adds each measured shift to the
three shipped model curves and recomputes the covariance-correct chi^2
against the bright-masked Herschel measurement, exactly as
`herschel_model_curves.py` does (same data vector, same bootstrap
covariance, same Hartlap factor).  No simulation is run and no survey data
are needed.

Assumptions (stated, not tested here)
-------------------------------------
* The shift measured for the Schechter counts is applied to all three models.
* The shift measured on noiseless Gaussian-beam maps (sigma_c = 8.06
  mJy/beam) is applied to the matched-filter forward-model curves at the
  same u.
* The shift is interpolated linearly between its thresholds (25, 30, 40, 50
  mJy/beam inside the comparison window).

Inputs (all shipped)
--------------------
    results/herschel_model_curves_350.npz     model curves (module H5)
    results/herschel_unlensed_v3_350.npz      data vector and bootstrap
    ../Simulations/results/clustering_bias_results.csv

Output
------
Printed table, and results/herschel_clustering_chi2.csv (or the file named
by the environment variable CIB_CLUSTERING_CHI2_OUT).  Columns chi2_* use
the Hartlap factor of the bootstrap replicates, chi2cut_* that of the
cutouts.

Usage:  python herschel_clustering_chi2.py        (numpy only; < 1 s)
"""

# %% imports and inputs
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SHIFT_CSV = os.path.normpath(os.path.join(
    HERE, "..", "Simulations", "results", "clustering_bias_results.csv"))
OUT_CSV = os.environ.get("CIB_CLUSTERING_CHI2_OUT",
                         os.path.join(RES, "herschel_clustering_chi2.csv"))
MODELS = ("Schechter", "DPL", "SPL")
#  arms of clustering_bias_test.py, in the order of the output table
ARM_ORDER = ("def_b1", "def_b2", "def_b2p67", "def_b3", "def_b3_s10",
             "def_b5p3", "def_b5p3_s10", "def_b8")


def read_shifts(path=SHIFT_CSV, beam="spire"):
    """Clustered-minus-Poisson shifts of xi-hat at one beam.

    Returns {arm: (u, dxi_vs_P)} with u sorted in increasing order."""
    out = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["beam"] == beam:
                out.setdefault(r["arm"], []).append(
                    (float(r["u"]), float(r["dxi_vs_P"])))
    return {a: tuple(np.array(sorted(v)).T) for a, v in out.items()}


def load_data():
    """Data vector, inverse covariance and Hartlap factors, as in
    herschel_model_curves.py.  Returns a dictionary."""
    v3 = np.load(os.path.join(RES, "herschel_unlensed_v3_350.npz"),
                 allow_pickle=True)
    u, xim, boot = v3["u_grid"], v3["xi_masked"], v3["boot_masked"]
    sel = (u <= float(v3["u_max_masked"])) & np.isfinite(xim)
    p = int(sel.sum())
    bm = boot[:, sel]
    good = np.isfinite(bm).all(axis=1)
    n_boot, n_cut = int(good.sum()), int(v3["n_cutouts"])
    hart_boot = (n_boot - p - 2) / (n_boot - 1)
    hart_cut = (n_cut - p - 2) / (n_cut - 1)
    cov = np.cov(bm[good], rowvar=False)
    return dict(u=u[sel], xi=xim[sel], cov=cov,
                cinv=np.linalg.inv(cov) * hart_boot,
                hart_boot=hart_boot, hart_cut=hart_cut)


def chi2(data, u_fine, curve):
    """Covariance-correct chi^2 of one model curve (on u_fine) vs the data."""
    r = data["xi"] - np.interp(data["u"], u_fine, curve)
    return float(r @ data["cinv"] @ r)


# %% main
def main():
    """Print the chi^2 table for every measured shift and write the CSV."""
    mc = np.load(os.path.join(RES, "herschel_model_curves_350.npz"),
                 allow_pickle=True)
    u_fine = mc["u_fine"]
    data, shifts = load_data(), read_shifts()

    def shift_on(arm):
        if arm == "none":
            return np.zeros_like(u_fine)
        return np.interp(u_fine, *shifts[arm])

    print("thresholds: %d (u = %.1f-%.1f mJy/beam); Hartlap %.4f "
          "(replicates), %.4f (cutouts)"
          % (data["u"].size, data["u"].min(), data["u"].max(),
             data["hart_boot"], data["hart_cut"]))
    print("data  xi_masked:", np.round(data["xi"], 3))
    print("data  error    :", np.round(np.sqrt(np.diag(data["cov"])), 3))
    print("\n%-14s %28s   %28s   %s"
          % ("shift applied", "chi2 (Sch / DPL / SPL)", "cutout-Hartlap",
             "shift at u = 25, 30, 40, 50"))
    rows = []
    for arm in ("none",) + tuple(a for a in ARM_ORDER if a in shifts):
        s = shift_on(arm)
        c = [chi2(data, u_fine, mc["FM_%s_xi" % m] + s) for m in MODELS]
        cc = [x * data["hart_cut"] / data["hart_boot"] for x in c]
        s4 = np.interp([25, 30, 40, 50], u_fine, s)
        print("%-14s %8.1f %8.1f %8.1f     %8.1f %8.1f %8.1f     %s"
              % (arm, *c, *cc, " ".join("%+.3f" % x for x in s4)))
        rows.append([arm] + ["%.2f" % x for x in c + cc])
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["shift", "chi2_Sch", "chi2_DPL", "chi2_SPL",
                    "chi2cut_Sch", "chi2cut_DPL", "chi2cut_SPL"])
        w.writerows(rows)
    print("\nwrote", OUT_CSV)

    # residual of the Schechter curve, per threshold, with and without shift
    print("\nSchechter residual (data - model) per threshold:")
    print("  u           :", " ".join("%6.1f" % x for x in data["u"]))
    for arm in ("none", "def_b2p67", "def_b3_s10", "def_b5p3"):
        if arm != "none" and arm not in shifts:
            continue
        r = data["xi"] - np.interp(data["u"], u_fine,
                                   mc["FM_Schechter_xi"] + shift_on(arm))
        print("  %-12s:" % arm, " ".join("%+6.3f" % x for x in r))
    return rows


if __name__ == "__main__":
    main()
