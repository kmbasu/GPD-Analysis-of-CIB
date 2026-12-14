"""
clustering_bias_test.py -- sensitivity of the tail statistics to a
flux-dependent (luminosity-dependent) source clustering
==========================================================================

Paper: Sect. 3.3 and App. F.3-F.5 of the revised A&A version (Table F.2).
(Development name of this script: ldc_clustering_test.py.)

Purpose
-------
The clustering tests of `where_clustering_matters.py` assume that all sources
share one modulation field 1 + delta (luminosity-independent clustering).
Brighter CIB sources cluster more strongly.  This script tests whether that
changes

  (1) the shape parameter xi-hat(u) of the declustered peaks,
  (2) the realization scatter of xi-hat(u), and
  (3) the over-dispersion (Fano factor) of the exceedance counts.

Model
-----
The clustered mode of `simulate_maps.CIBMapSimulator` places every source
with probability proportional to 1 + delta = exp(g - var_g/2), with g a
Gaussian field (lognormal model of Coles & Jones 1991).  Here sources with
flux S >= S_SPLIT are instead placed with probability proportional to

        1 + delta_b = exp(b g - b^2 var_g / 2)        (unit mean),

a lognormal field built from the SAME Gaussian g with bias b (the power-law
bias of Mann, Peacock & Heavens 1998: 1 + xi_b = (1 + xi)^(b^2)).  To leading
order its auto-correlation is b^2 xi_delta and its cross-correlation with
the faint population is b xi_delta.  b = 1 reproduces the library's clustered
map bit for bit (same random stream; check with the `selftest` command).
Sources below S_SPLIT are untouched.

This is a sensitivity test with a step-function bias, not a halo model.

Configuration
-------------
As in `where_clustering_matters.py`: fitted 350 um Schechter, S_min = 0.1
mJy, S_cut = 100 mJy, sigma_N = 0, 1024^2 maps.  Two beams: "spire" (25",
5" pixels) and "ccat" (15", 3" pixels).  Two amplitude conventions: "def"
(clustering power = shot power at l = 2000) and "q1" (modulation anchored to
the measured CIB monopole).  The paper uses 192 maps per arm, seeds 500 + i.
The b = 2.7 column of Table F.2 is the arm def_b2p67 (b = 2.67).

Usage
-----
    python clustering_bias_test.py selftest
    python clustering_bias_test.py harvest <beam> <arm> <first> <last>
    python clustering_bias_test.py analyse <beam>
    python clustering_bias_test.py export [out.csv]

`harvest` simulates maps first..last-1 of one arm and caches, per map, the
declustered peaks and the exceedance counts in cells, so runs can be chunked
and run in parallel.  `analyse` prints the three measurements for one beam.
`export` writes them for both beams to a CSV file (default:
Simulations/results/clustering_bias_results.csv, the shipped file, which is
read by Herschel_analysis/herschel_clustering_chi2.py).

Arms: see the ARMS dictionary (P = Poisson; def_bX = default amplitude, bias X
above 20 mJy; *_s10 = bias applied above 10 mJy; q1_bX = monopole-anchored).

Cache: Simulations/tmp/clustering_bias_cache/ (ignored by git), or the
directory named by the environment variable CIB_BIAS_CACHE.

Run time: about 1 s per map on one core of a laptop-class machine, so the
full set of the paper (20 beam-arm pairs x 192 maps) takes about 1 core-hour.
`export` on the complete cache takes about 1 minute, `selftest` a few seconds.

Libraries: numpy and scipy only (plus analysis_modules/).
"""

# %% imports and configuration
import csv
import os
import sys

import numpy as np
from scipy.ndimage import maximum_filter

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..", "..",
                                                 "analysis_modules")))

import verify_clustering_mode as V                       # noqa: E402
from simulate_maps import (CIBMapSimulator,              # noqa: E402
                           gaussian_beam_convolve, _gaussian_field_from_cl)
from gpd_tail import beam_declustered_peaks, fit_gpd     # noqa: E402

CACHE = os.environ.get("CIB_BIAS_CACHE", os.path.normpath(os.path.join(
    _HERE, "..", "tmp", "clustering_bias_cache")))
OUT_CSV = os.path.normpath(os.path.join(_HERE, "..", "results",
                                        "clustering_bias_results.csv"))
S_SPLIT = 20.0                       # mJy: sources above this get bias b
Q1_MEASURED = 0.576e6 * (np.pi / 180.0) ** 2 * 1e3       # mJy deg^-2
BEAMS = {"spire": dict(beam=25.0, pix=5.0, npix=1024, block=256,
                       u=[10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0]),
         "ccat": dict(beam=15.0, pix=3.0, npix=1024, block=256,
                      u=[6.0, 10.0, 15.0, 20.0, 26.0, 35.0, 45.0])}
#  arm: (clustering mode, reference monopole or None, bias b, split flux)
ARMS = {"P": (None, None, 1.0, S_SPLIT),
        "def_b1": ("lognormal", None, 1.0, S_SPLIT),
        "def_b2": ("lognormal", None, 2.0, S_SPLIT),
        "def_b2p67": ("lognormal", None, 2.67, S_SPLIT),
        "def_b3": ("lognormal", None, 3.0, S_SPLIT),
        "def_b5p3": ("lognormal", None, 5.3, S_SPLIT),
        "def_b8": ("lognormal", None, 8.0, S_SPLIT),
        "def_b3_s10": ("lognormal", None, 3.0, 10.0),
        "def_b5p3_s10": ("lognormal", None, 5.3, 10.0),
        "q1_b1": ("lognormal", Q1_MEASURED, 1.0, S_SPLIT),
        "q1_b2": ("lognormal", Q1_MEASURED, 2.0, S_SPLIT)}
CSV_COLUMNS = ["beam", "u", "arm", "n_maps", "xi_P", "dxi_vs_P", "err_vs_P",
               "dxi_vs_b1", "err_vs_b1", "sd_ratio", "F", "F_P", "rms_infl",
               "N_ratio", "map_rms"]


# %% simulator with a flux-dependent bias
class BiasedSim(CIBMapSimulator):
    """CIBMapSimulator whose sources above `s_split` follow a lognormal
    field of bias `bias` built on the same Gaussian field as the faint
    population.  Unlensed, noiseless maps only (the set-up of Table F.2)."""

    def set_bias(self, bias, s_split):
        """Set the bias b and the flux [mJy] above which it applies."""
        self.bias, self.s_split = float(bias), float(s_split)

    def make_map(self, seed=None, mean_subtract=True):
        """One map [mJy/beam].  The random stream is the one of the parent
        class, so bias = 1 reproduces the parent map bit for bit."""
        if self.clustering is None:
            return super().make_map(seed=seed, mean_subtract=mean_subtract)
        rng = np.random.default_rng(seed)
        g = _gaussian_field_from_cl(self._cl_gauss, self._box_rad, rng)
        d1 = np.exp(g - 0.5 * g.var())
        d1 /= d1.mean()
        cdf1 = np.cumsum(d1.ravel())
        cdf1 /= cdf1[-1]
        if self.bias != 1.0:
            db = np.exp(self.bias * g - 0.5 * self.bias ** 2 * g.var())
            cdfb = np.cumsum(db.ravel())
            cdfb /= cdfb[-1]
        else:
            cdfb = cdf1
        lam = self.cnts.dnds(self.s_mid) * self.ds * self.om_pix \
            * self.npix ** 2
        flat = np.zeros(self.npix * self.npix)
        for s, l_tot in zip(self.s_mid, lam):
            n_tot = rng.poisson(l_tot)
            if n_tot == 0:
                continue
            cdf = cdfb if s >= self.s_split else cdf1
            idx = np.searchsorted(cdf, rng.random(n_tot))
            np.add.at(flat, np.minimum(idx, flat.size - 1), s)
        smooth = gaussian_beam_convolve(flat.reshape(self.npix, self.npix),
                                        self.beam_fwhm_pix)
        if mean_subtract:
            smooth -= smooth.mean()
        return smooth


def make_sim(beam, arm, npix=None):
    """Build the simulator of one (beam, arm) pair."""
    c, (clus, q1ref, bias, split) = BEAMS[beam], ARMS[arm]
    kw = {} if q1ref is None else dict(cl_q1_ref=q1ref)
    sim = BiasedSim(V.counts_350um(), c["beam"], c["pix"],
                    npix=npix or c["npix"], sigma_noise=0.0, s_cut=V.S_CUT,
                    clustering=clus, **kw)
    sim.set_bias(bias, split)
    return sim


def selftest(npix=512, seed=500):
    """Check that the b = 1 arm equals the library's clustered map and that
    the Poisson arm equals the library's Poisson map (same seed)."""
    c = BEAMS["spire"]
    for arm, clus in (("def_b1", "lognormal"), ("P", None)):
        ref = CIBMapSimulator(V.counts_350um(), c["beam"], c["pix"],
                              npix=npix, sigma_noise=0.0, s_cut=V.S_CUT,
                              clustering=clus).make_map(seed=seed)
        new = make_sim("spire", arm, npix=npix).make_map(seed=seed)
        diff = float(np.abs(new - ref).max())
        print(f"arm {arm:7s}: max |map - library map| = {diff:.3g} mJy/beam")
        assert diff == 0.0
    print("selftest passed")


# %% harvest: per-map peaks and per-cell exceedance counts, cached
def harvest(beam, arm, first, last):
    """Simulate maps `first`..`last`-1 of one arm and cache, per map, the
    declustered peaks and the exceedance counts in cells."""
    c = BEAMS[beam]
    os.makedirs(CACHE, exist_ok=True)
    sim, nb = None, c["npix"] // c["block"]
    for i in range(first, last):
        f = os.path.join(CACHE, f"{beam}_{arm}_{i:03d}.npz")
        if os.path.exists(f):
            continue
        if sim is None:
            sim = make_sim(beam, arm)
        m = sim.make_map(seed=500 + i)
        pk = beam_declustered_peaks(m, sim.beam_fwhm_pix).astype(np.float32)
        size = max(1, int(round(sim.beam_fwhm_pix)))
        loc = (m == maximum_filter(m, size=size))
        cells = np.array([(loc & (m > u)).reshape(nb, c["block"], nb,
                          c["block"]).sum(axis=(1, 3)).ravel()
                          for u in c["u"]], dtype=np.int32)
        np.savez(f, peaks=pk, cells=cells, rms=np.float32(m.std()))


def load(beam, arm):
    """All cached maps of one arm: list of peak arrays, cell counts, rms."""
    pk, cells, rms, i = [], [], [], 0
    while os.path.exists(os.path.join(CACHE, f"{beam}_{arm}_{i:03d}.npz")):
        z = np.load(os.path.join(CACHE, f"{beam}_{arm}_{i:03d}.npz"))
        pk.append(z["peaks"]); cells.append(z["cells"]); rms.append(z["rms"])
        i += 1
    return pk, np.array(cells), np.array(rms)


def xi_of(peaks, u):
    """GPD shape of the exceedances of `peaks` above u."""
    return fit_gpd(peaks[peaks > u] - u)["xi"]


# %% analysis
def measure(beam, group=4):
    """The three measurements of one beam, as a list of dictionaries (one
    per threshold and clustered arm; keys = CSV_COLUMNS).

    xi-hat is fitted on the pooled peaks.  Its error and the realization
    scatter come from groups of `group` maps (same seeds in every arm, so
    differences are paired).  dxi_vs_b1 is the shift relative to the b = 1
    arm of the same amplitude convention.  F is the Fano factor of the
    exceedance counts in cells, rms_infl = sqrt(F / F_P), N_ratio the mean
    count relative to Poisson, map_rms the mean map rms [mJy/beam]."""
    c = BEAMS[beam]
    data = {a: load(beam, a) for a in ARMS}
    data = {a: d for a, d in data.items() if len(d[0])}
    if "P" not in data:
        raise SystemExit(f"no cached Poisson maps for beam {beam} in {CACHE}")
    n = min(len(d[0]) for d in data.values())
    ng = n // group

    def grouped(a, u):
        pk = data[a][0]
        return np.array([xi_of(np.concatenate(pk[k * group:(k + 1) * group]),
                               u) for k in range(ng)])

    rows = []
    for iu, u in enumerate(c["u"]):
        g_arm = {a: grouped(a, u) for a in data}
        x_arm = {a: xi_of(np.concatenate(data[a][0][:n]), u) for a in data}
        cp = data["P"][1][:n, iu].ravel().astype(float)
        f_p = cp.var(ddof=1) / cp.mean()
        for a in data:
            if a == "P":
                continue
            ref = "def_b1" if a.startswith("def") else "q1_b1"
            d = g_arm[a] - g_arm["P"]
            if a != ref and ref in data:
                d2 = g_arm[a] - g_arm[ref]
                dxi_b1 = x_arm[a] - x_arm[ref]
                err_b1 = d2.std(ddof=1) / np.sqrt(ng)
            else:
                dxi_b1, err_b1 = 0.0, 0.0
            cc = data[a][1][:n, iu].ravel().astype(float)
            fano = cc.var(ddof=1) / cc.mean()
            rows.append(dict(
                beam=beam, u=u, arm=a, n_maps=n, xi_P=x_arm["P"],
                dxi_vs_P=x_arm[a] - x_arm["P"],
                err_vs_P=d.std(ddof=1) / np.sqrt(ng),
                dxi_vs_b1=dxi_b1, err_vs_b1=err_b1,
                sd_ratio=g_arm[a].std(ddof=1) / g_arm["P"].std(ddof=1),
                F=fano, F_P=f_p, rms_infl=np.sqrt(fano / f_p),
                N_ratio=cc.mean() / cp.mean(),
                map_rms=float(data[a][2][:n].mean())))
    return rows


def analyse(beam):
    """Print the measurements of one beam."""
    c = BEAMS[beam]
    rows = measure(beam)
    n = rows[0]["n_maps"]
    area = (c["npix"] * c["pix"] / 3600.0) ** 2
    print(f"\n=== beam {beam}: {c['beam']}\" , {n} maps per arm "
          f"({n * area:.0f} deg^2), groups of 4 maps ===")
    for u in c["u"]:
        sub = [r for r in rows if r["u"] == u]
        print(f"\nu = {u:5.1f} mJy/beam   xi_P = {sub[0]['xi_P']:+.4f}   "
              f"F_P = {sub[0]['F_P']:.2f}")
        for r in sub:
            print(f"   {r['arm']:12s} dxi(vs P) = {r['dxi_vs_P']:+.4f} +- "
                  f"{r['err_vs_P']:.4f}   dxi(vs b=1) = {r['dxi_vs_b1']:+.4f}"
                  f" +- {r['err_vs_b1']:.4f}   sd ratio = {r['sd_ratio']:.2f}"
                  f"   F = {r['F']:.2f}  sqrt(F/F_P) = {r['rms_infl']:.2f}"
                  f"   N/N_P = {r['N_ratio']:.3f}   rms = {r['map_rms']:.2f}")


def export(path=OUT_CSV):
    """Write the measurements of both beams to a CSV file."""
    rows = [r for beam in BEAMS for r in measure(beam)]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(CSV_COLUMNS)
        for r in rows:
            w.writerow([r[k] if k in ("beam", "arm", "n_maps")
                        else "%.5f" % r[k] for k in CSV_COLUMNS])
    print(f"wrote {len(rows)} rows to {path}")


# %% command line
if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "selftest":
        selftest()
    elif cmd == "harvest":
        harvest(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    elif cmd == "analyse":
        analyse(sys.argv[2])
    elif cmd == "export":
        export(*sys.argv[2:3])
    else:
        raise SystemExit(__doc__)
