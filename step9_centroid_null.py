#!/usr/bin/env python3
"""
STEP 9 (run this on your Mac, it needs internet the first time).

Empirical uncertainty for the SPOC centroid test in Section 6.6 of the paper.

The formal error used in step 4 (sqrt(var_in/n_in + var_out/n_out)) assumes every cadence is
independent. TESS centroid noise is correlated, so that error is too small. Here the same
in-eclipse minus out-of-eclipse centroid shift is measured at many FAKE periods, where no eclipse
lines up, and the scatter of those fake shifts is the realistic uncertainty.

Example
  python3 step9_centroid_null.py
Output: followup/TIC359791122_centroid_null.txt and followup/TIC359791122_centroid_null.png
"""
import argparse
import os
import shutil
import sys

import numpy as np

TIC = 359791122
P_TRUE = 0.36308095          # final period from the eclipse timing (Table 7)
DEPTH = 0.014                # observed fractional depth used in Equation (4)
PIXEL = 21.0                 # arcsec per TESS pixel


def load_spoc_sector80(outdir):
    from astropy.io import fits
    cache = os.path.join(outdir, "_spoc_s80")
    path = None
    for root, _d, files in os.walk(cache):
        for fn in files:
            if fn.endswith("_lc.fits"):
                with fits.open(os.path.join(root, fn)) as h:
                    if int(h[0].header["SECTOR"]) == 80:
                        path = os.path.join(root, fn)
    if path is None:
        from astroquery.mast import Observations
        print("Asking MAST for the SPOC light curve of TIC %d ..." % TIC)
        obs = Observations.query_criteria(obs_collection="TESS", dataproduct_type="timeseries",
                                          target_name=str(TIC), provenance_name="SPOC")
        prods = Observations.get_product_list(obs)
        keep = [i for i, nme in enumerate(prods["productFilename"]) if str(nme).endswith("_lc.fits")]
        Observations.download_products(prods[keep], download_dir=cache, mrp_only=False)
        for root, _d, files in os.walk(cache):
            for fn in files:
                if fn.endswith("_lc.fits"):
                    with fits.open(os.path.join(root, fn)) as h:
                        if int(h[0].header["SECTOR"]) == 80:
                            path = os.path.join(root, fn)
    if path is None:
        sys.exit("Could not find the Sector 80 SPOC file.")
    with fits.open(path) as h:
        d = h[1].data
        t = np.array(d["TIME"], float); f = np.array(d["PDCSAP_FLUX"], float)
        q = np.array(d["QUALITY"], int)
        c1 = np.array(d["MOM_CENTR1"], float); c2 = np.array(d["MOM_CENTR2"], float)
    m = np.isfinite(t) & np.isfinite(f) & np.isfinite(c1) & np.isfinite(c2) & (q == 0)
    return t[m], f[m] / np.median(f[m]), c1[m], c2[m]


def detrend(c):
    from scipy.ndimage import median_filter
    return c - median_filter(c, size=min(1081, (len(c) // 2) * 2 - 1), mode="nearest")


def shift_at(t, c, P, ph0):
    """Same statistic as step 4: mean in-window minus mean far from the window, in milli-pixels."""
    dphi = ((t / P) % 1.0 - ph0 + 0.5) % 1.0 - 0.5
    inn = np.abs(dphi) < 0.07
    out = np.abs(dphi) > 0.2
    if inn.sum() < 50 or out.sum() < 50:
        return np.nan
    return 1000.0 * (c[inn].mean() - c[out].mean())


def real_phase(t, f, P):
    nb = 100
    b = (((t / P) % 1.0) * nb).astype(int)
    med = np.array([np.median(f[b == i]) if (b == i).sum() > 5 else np.nan for i in range(nb)])
    return (np.nanargmin(med) + 0.5) / nb


def run(t, f, c1, c2, n_fake, seed=1):
    rng = np.random.default_rng(seed)
    c1d, c2d = detrend(c1), detrend(c2)
    ph0 = real_phase(t, f, P_TRUE)
    real = (shift_at(t, c1d, P_TRUE, ph0), shift_at(t, c2d, P_TRUE, ph0))
    fake = []
    while len(fake) < n_fake:
        P = rng.uniform(0.30, 0.45)
        if abs(P - P_TRUE) < 0.01:
            continue
        ph = rng.uniform(0, 1)
        a, b = shift_at(t, c1d, P, ph), shift_at(t, c2d, P, ph)
        if np.isfinite(a) and np.isfinite(b):
            fake.append((a, b))
    return real, np.array(fake)


def report(real, fake):
    tot_real = float(np.hypot(*real))
    tot = np.hypot(fake[:, 0], fake[:, 1])
    L95, L99 = np.percentile(tot, 95), np.percentile(tot, 99)
    lines = []
    lines.append("Real shift at the eclipse phase: column %+.3f, row %+.3f, total %.3f millipixels" % (real[0], real[1], tot_real))
    lines.append("Formal error used so far: about 0.08 millipixels per axis")
    lines.append("Fake periods used: %d (0.30 to 0.45 d, random phase, true period excluded)" % len(fake))
    lines.append("Scatter (standard deviation) of fake shifts: column %.3f, row %.3f millipixels" % (fake[:, 0].std(), fake[:, 1].std()))
    lines.append("Total shift of fake periods: median %.3f, 95th percentile %.3f, 99th percentile %.3f millipixels" % (np.median(tot), L95, L99))
    lines.append("Fraction of fake periods with a total shift >= the real one: %.3f" % np.mean(tot >= tot_real))
    lines.append("")
    lines.append("Detection limit L (99th percentile) = %.2f millipixels" % L99)
    for name, L in (("95%", L95), ("99%", L99)):
        s = L / (DEPTH * 1000.0)
        lines.append("  %s limit: contaminating source within %.3f pixels = %.2f arcsec of the target" % (name, s, s * PIXEL))
    lines.append("Neighbor at 2.6 arcsec would shift by %.2f millipixels; fraction of fake periods that reach this: %.3f"
                 % (DEPTH * 1000 * 2.6 / PIXEL, np.mean(tot >= DEPTH * 1000 * 2.6 / PIXEL)))
    lines.append("Source at 10 arcsec would shift by %.2f millipixels; fraction of fake periods that reach this: %.3f"
                 % (DEPTH * 1000 * 10 / PIXEL, np.mean(tot >= DEPTH * 1000 * 10 / PIXEL)))
    return "\n".join(lines), tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="followup")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--selftest", action="store_true", help="run on synthetic data, no download")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.selftest:
        rng = np.random.default_rng(0)
        t = np.arange(0, 26, 2 / 1440.0)
        t = t[(t < 12) | (t > 18.6)]
        f = 1 - 0.014 * (np.abs(((t / P_TRUE) % 1.0) - 0.0 + 0.5) % 1.0 - 0.5 < 0.04)
        red = np.cumsum(rng.normal(0, 1, len(t)))
        red = np.convolve(red, np.ones(200) / 200, mode="same")
        c1 = 0.0005 * red / red.std() + rng.normal(0, 0.002, len(t))
        c2 = 0.0005 * rng.permutation(red) / red.std() + rng.normal(0, 0.002, len(t))
        real, fake = run(t, f, c1, c2, 300)
    else:
        t, f, c1, c2 = load_spoc_sector80(a.out)
        real, fake = run(t, f, c1, c2, a.n)
    text, tot = report(real, fake)
    print(text)
    if not a.selftest:
        base = os.path.join(a.out, "TIC%d_centroid_null" % TIC)
        open(base + ".txt", "w").write(text + "\n")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(tot, bins=40, color="#9ecae1")
        ax.axvline(np.hypot(*real), color="#d1495b", label="real eclipse shift")
        ax.axvline(np.percentile(tot, 99), color="k", ls="--", label="99th percentile")
        ax.set_xlabel("total centroid shift (millipixels)"); ax.set_ylabel("fake periods")
        ax.legend(); fig.tight_layout(); fig.savefig(base + ".png", dpi=120)
        print("\nWrote %s.txt and %s.png" % (base, base))


if __name__ == "__main__":
    main()
