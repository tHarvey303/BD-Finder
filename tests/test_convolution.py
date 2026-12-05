"""Synthetic-photometry convention of StarFit._convolve_sed.

The band average of f_nu through a photon-counting response T is
    <f_nu> = int T f_nu dlambda / lambda / int T dlambda / lambda.
These tests use synthetic filters, so they need no network access or model files.
"""
import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from BDFit.StarFit import StarFit

_trapezoid = getattr(np, "trapezoid", None) or np.trapz

LAM0_UM = 1.5   # filter centre (micron)
SIGMA = 0.12    # Gaussian width in ln(lambda): a broad filter, lambda/dlambda ~ 3


def _starfit_with_filters(filters):
    """A StarFit with the given {name: (wav_A, trans)} curves, without SVO or model grids."""
    s = StarFit.__new__(StarFit)
    s.model_filters = list(filters)
    s.band_codes = {name: name for name in filters}
    s.transmission_profiles = dict(filters)
    return s


def _lognormal_filter(lam0_um=LAM0_UM, sigma=SIGMA, n=4000):
    x = np.linspace(-5 * sigma, 5 * sigma, n)
    wav_A = lam0_um * 1e4 * np.exp(x)
    return wav_A, np.exp(-0.5 * (x / sigma) ** 2)


def _sed_grid_um(min_um=0.3, max_um=12.0, R=300):
    """Same sampling as StarFit._generate_wav_sampling (constant R, step 1 + 0.5 / R)."""
    n = int(np.ceil(np.log(max_um / min_um) / np.log(1 + 0.5 / R))) + 1
    return min_um * (1 + 0.5 / R) ** np.arange(n)


def _legacy_band_flux(wav_um, fnu, wav_A, trans):
    """The pre-0.2.0 formula: f_lambda photon weight (T * lambda) applied to f_nu."""
    wf = wav_A * 1e-4
    m = (wav_um > wf.min()) & (wav_um < wf.max())
    t = np.interp(wav_um[m], wf, trans)
    return _trapezoid(t * fnu[m] * wav_um[m], wav_um[m]) / _trapezoid(trans * wf, wf)


@pytest.fixture
def starfit():
    return _starfit_with_filters({"GAUSS": _lognormal_filter()})


def test_flat_fnu_returns_input_flux(starfit):
    wav = _sed_grid_um()
    fnu = np.full(wav.size, 1234.5) * u.nJy
    (flux,) = starfit._convolve_sed(fnu, wav * u.um, ["GAUSS"], input="flux")
    assert flux.unit == u.nJy
    assert flux.value == pytest.approx(1234.5, rel=1e-6)


def test_flat_fnu_returns_input_magnitude(starfit):
    wav = _sed_grid_um()
    mags = np.full(wav.size, 23.7) * u.ABmag
    (mag,) = starfit._convolve_sed(mags, wav * u.um, ["GAUSS"], input="mag")
    assert mag.to_value(u.ABmag) == pytest.approx(23.7, abs=1e-6)


def test_flat_fnu_unchanged_from_legacy_weighting(starfit):
    """A flat f_nu SED has the same band average under either weighting."""
    wav = _sed_grid_um()
    fnu = np.full(wav.size, 1000.0)
    (flux,) = starfit._convolve_sed(fnu * u.nJy, wav * u.um, ["GAUSS"], input="flux")
    legacy = _legacy_band_flux(wav, fnu, *_lognormal_filter())
    assert flux.value == pytest.approx(legacy, rel=1e-6)
    assert flux.value == pytest.approx(1000.0, rel=1e-6)


@pytest.mark.parametrize("alpha", [-2.0, -1.0, 1.0, 2.0, 4.0])
def test_power_law_matches_analytic_band_average(starfit, alpha):
    # f_nu = (lambda / 1 um)^alpha. For T = exp(-(ln lambda - ln lambda0)^2 / 2 sigma^2),
    # int T lambda^alpha dlambda / lambda = sqrt(2 pi) sigma lambda0^alpha exp(alpha^2 sigma^2 / 2), so
    # <f_nu> = lambda0^alpha exp(alpha^2 sigma^2 / 2).
    wav = _sed_grid_um()
    fnu = wav ** alpha * u.Jy
    (flux,) = starfit._convolve_sed(fnu, wav * u.um, ["GAUSS"], input="flux")
    expected = LAM0_UM ** alpha * np.exp(0.5 * alpha ** 2 * SIGMA ** 2)
    assert flux.to_value(u.Jy) == pytest.approx(expected, rel=1e-5)

    # The legacy T * lambda weighting gives lambda0^alpha exp((alpha^2 + 4 alpha) sigma^2 / 2) instead,
    # i.e. off by -2.5 log10(e) * 2 alpha sigma^2 mag (0.06 mag for alpha = 2 here): make sure that
    # is not what the code does.
    legacy = _legacy_band_flux(wav, fnu.value, *_lognormal_filter())
    assert legacy == pytest.approx(expected * np.exp(2 * alpha * SIGMA ** 2), rel=1e-5)
    assert abs(2.5 * np.log10(legacy / flux.to_value(u.Jy))) > 0.02


def test_magnitude_input_matches_flux_input(starfit):
    wav = _sed_grid_um()
    fnu = (1000.0 * (wav / LAM0_UM) ** 2.5) * u.nJy
    (flux,) = starfit._convolve_sed(fnu, wav * u.um, ["GAUSS"], input="flux")
    (mag,) = starfit._convolve_sed(fnu.to(u.ABmag), wav * u.um, ["GAUSS"], input="mag")
    assert mag.to_value(u.ABmag) == pytest.approx(flux.to(u.ABmag).value, abs=1e-6)


def test_table_columns_as_in_build_template_grid(starfit):
    """build_template_grid passes ECSV columns: wavelength in Angstrom, f_nu in nJy."""
    wav = _sed_grid_um()
    table = Table()
    table["wav"] = wav * 1e4 * u.AA
    table["flux_nu"] = (wav / LAM0_UM) ** -1.5 * 1e-29 * u.erg / (u.cm ** 2 * u.s * u.Hz)
    table["flux_njy"] = table["flux_nu"].to(u.nJy) * 1e-22
    (flux,) = starfit._convolve_sed(table["flux_njy"], table["wav"].to(u.um), ["GAUSS"], input="flux")
    expected = 1e-29 * 1e32 * 1e-22 * np.exp(0.5 * 1.5 ** 2 * SIGMA ** 2)   # nJy
    assert flux.unit == u.nJy
    assert flux.value == pytest.approx(expected, rel=1e-5)


def test_unsorted_and_nonfinite_samples(starfit):
    wav = _sed_grid_um()
    fnu = wav ** 2.0
    fnu[::50] = np.nan
    order = np.random.default_rng(1).permutation(wav.size)
    (flux,) = starfit._convolve_sed(fnu[order] * u.Jy, wav[order] * u.um, ["GAUSS"], input="flux")
    expected = LAM0_UM ** 2 * np.exp(2 * SIGMA ** 2)
    assert flux.to_value(u.Jy) == pytest.approx(expected, rel=1e-4)


def test_no_overlap_gives_zero_flux_or_99_mag(starfit):
    wav = np.linspace(3.0, 5.0, 200)
    (flux,) = starfit._convolve_sed(np.ones(wav.size) * u.nJy, wav * u.um, ["GAUSS"], input="flux")
    (mag,) = starfit._convolve_sed(np.full(wav.size, 20.0) * u.ABmag, wav * u.um, ["GAUSS"], input="mag")
    assert flux.value == 0
    assert mag.to_value(u.ABmag) == 99
