"""Degrees of freedom of star_min_chinu (chi2 update merged from empirical-ucd-templates, 5217153).

chi2_nu = chi2_min / (N_used - 1), where N_used counts the bands that carried weight in the best fit:
the object has data there AND the best template covers the band. Bands without data that the template
does not cover must not be subtracted a second time. No network access or model files needed.
"""
import numpy as np

from BDFit.StarFit import StarFit


def _bare(fnu, efnu):
    s = StarFit.__new__(StarFit)
    s.verbose = False
    s.fnu = np.asarray(fnu, float)
    s.efnu = np.asarray(efnu, float)
    s.ok_data = np.isfinite(s.fnu) & np.isfinite(s.efnu) & (s.efnu > 0)
    s.zp = np.ones_like(s.fnu)
    s.nusefilt = s.ok_data.sum(axis=1)
    return s


# 6 bands, 2 templates (rows: templates, columns: bands, as reduced_template_grid)
GRID = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                 [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]])


def test_dof_counts_bands_with_data_and_coverage():
    rng = np.random.default_rng(0)
    truth = 10 * GRID[0]
    fnu = truth + rng.normal(scale=0.5, size=6)
    efnu = np.full(6, 0.5)
    fnu[[1, 4]] = np.nan                          # object 0: no data in bands 1 and 4
    fnu = np.vstack([fnu, truth])                  # object 1: data everywhere
    efnu = np.vstack([efnu, efnu])
    # template 0 does not cover bands 4 and 5; template 1 covers everything
    mask = np.ones_like(GRID)
    mask[0, [4, 5]] = 0
    s = _bare(fnu, efnu)
    res = s._fit_lsq_mask(GRID, filter_mask=mask)
    assert list(res['star_min_ix']) == [0, 0]
    # object 0: data in bands 0, 2, 3, 5; template 0 covers 0-3 -> used = {0, 2, 3} -> dof 2
    # (the old formula gave nusefilt - 1 - 2 masked bands = 4 - 1 - 2 = 1)
    # object 1: data in all 6, template 0 covers 0-3 -> used = 4 -> dof 3
    assert list(res['star_min_nband']) == [3, 4]
    np.testing.assert_allclose(res['star_min_chinu'], res['star_min_chi2'] / np.array([2, 3]))
    # chi2 itself is the weighted residual over the used bands only
    used = np.array([0, 2, 3])
    a = np.sum(fnu[0, used] * GRID[0, used]) / np.sum(GRID[0, used] ** 2)
    chi2 = np.sum((fnu[0, used] - a * GRID[0, used]) ** 2 / 0.25)
    np.testing.assert_allclose(res['star_min_chi2'][0], chi2, rtol=1e-5)


def test_dof_without_filter_mask_and_floor():
    fnu = np.array([[10.0, 20.0, np.nan, np.nan, np.nan, np.nan],
                    [10.0, np.nan, np.nan, np.nan, np.nan, np.nan]])
    efnu = np.ones_like(fnu)
    s = _bare(fnu, efnu)
    res = s._fit_lsq_mask(GRID, filter_mask=None)
    # 2 bands with data -> dof 1; 1 band -> dof floored at 1
    np.testing.assert_allclose(res['star_min_chinu'], res['star_min_chi2'] / np.array([1, 1]))
    assert np.all(np.isfinite(res['star_min_chinu']))
