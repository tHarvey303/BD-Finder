[![DOI](https://zenodo.org/badge/712418272.svg)](https://doi.org/10.5281/zenodo.18404281)

# BD Fitter


This python package is for fitting brown dwarf (substellar mass object) photometry.  It currently supports the Sonora Bobcat, Cholla, Diamondback and Elf Owl models, and the LOW-Z and ATMO2020 models.
Photometry for a range of filters is provided, and if more are needed the models are automatically downloaded from Zenodo/Harvard DataVerse if not found in directory code is run in.

Model links: 

[Sonora Bobcat](https://zenodo.org/records/5063476) ([Paper](https://iopscience.iop.org/article/10.3847/1538-4357/ac141d))

[Sonora Cholla](https://zenodo.org/records/4450269) ([Paper](https://iopscience.iop.org/article/10.3847/1538-4357/ac3140/meta))

[Sonora Diamondback](https://zenodo.org/records/12735103) ([Paper](https://iopscience.iop.org/article/10.3847/1538-4357/ad71d5/meta))

Sonora Elf Owl ([Y-Type](https://zenodo.org/records/10381250), [T-Type](https://zenodo.org/records/10385821), [L-Type](https://zenodo.org/records/10385987), [Paper](https://iopscience.iop.org/article/10.3847/1538-4357/ad18c2/meta))

[LOWZ](https://doi.org/10.7910/DVN/SJRXUO) ([Paper](https://iopscience.iop.org/article/10.3847/1538-4357/ac013c))

[ATMO2020](https://perso.ens-lyon.fr/isabelle.baraffe/ATMO2020/) ([Paper](https://www.aanda.org/articles/aa/full_html/2020/05/aa37381-19/aa37381-19.html))

An optional PHOENIX synthetic stellar (not sub-stellar) library is also supported, for use as a star/contaminant template set rather than for brown dwarf fitting itself. It is not included by default (`StarFit(libraries=['PHOENIX'])` to opt in) since it is a ~9GB download.

[PHOENIX](https://zenodo.org/records/17674612) ([Paper](https://doi.org/10.1051/0004-6361/201219058))

Please cite all fitted model papers and repositories DOIs if you use this code, this would not be possible without the hard work of the authors of these models.

## Changelog

**v0.3.0 (December 2026): consolidated branches, empirical UCD libraries, chi2_nu and fitting changes.**
- Consolidates the `empirical-ucd-templates` branch and the unpublished `eazy-compat` / `ucd-v3` work
  into `main`. The fix on `copilot/fix-brown-dwarf-template-issue` (band order in `fit_catalog`) was
  already on `main`; `tests/test_band_order.py` now covers it.
- New empirical ultracool-dwarf libraries `empirical_ucd_v3_synth_raw` (151 field dwarfs, M6-Y1) and
  `empirical_ucd_sd_v3_synth_raw` (42 subdwarfs), opt-in by name; see the section below. Their grids
  were built with the fixed (v0.2.0) convolution: compared with the grids built with the old weight,
  VIS is +0.44 mag (median), optical broad bands +0.1 to +0.23 mag (g bands -0.14), NISP and IRAC
  within ±0.04 mag, MIRI F560W -0.21 mag.
- `star_min_chinu`: the degrees of freedom are now the bands that carried weight in the best fit
  (data present and covered by the template) minus one. Before, every band the template did not
  cover was subtracted from `nusefilt - 1`, even where the object had no data, so chi2_nu was too
  large for partially covered templates. `star_chi2`, `star_tnorm` and the best template are unchanged.
- Normalisations are non-negative by default (`allow_negative=True` restores the old fit). This
  changes the best template only for objects whose best fit had a negative normalisation.
- EAZY-compatible error model (`zp`, `sys_err` on positive fluxes, `min_pc_err`, `template_err`,
  `require_full_coverage`), `fit_like_eazy`, and fixes to `_fit_lsq`, `subset=` fits, unknown bands in
  the middle of `bands`, and `get_template_name` with a subset of libraries; see "Fitting and the
  error model". Defaults are bit-identical apart from the two changes above.
- Optional `PHOENIX_HiRes` library definition (Husser+2013 HiRes, 0.05-5.5 um; not shipped).
- `src/BDFit/_version.py` is no longer tracked: setuptools_scm writes it at build/install time, so
  an install from a tag reports exactly that version (`BDFit.__version__`). `spectres` is now a
  declared dependency.

**v0.2.0 (December 2026): synthetic photometry fix; regenerate any photometry made with earlier versions.**
Before this release `_convolve_sed` averaged f_nu with the f_lambda photon-counting weight T(λ)·λ instead of
T(λ)/λ, so every photometry grid built by BDFit (including the grids shipped in `models/`) and every fit or
colour derived from them was biased. The bias depends on the SED slope and the filter width: flat-f_nu SEDs
are unaffected, medium bands moved by less than ~0.05 mag, and broad bands by 0.1-0.5 mag for brown-dwarf
templates (median shifts: Euclid VIS +0.3 to +0.45 mag, HST/HSC/MegaCam optical bands +0.1 to +0.3 mag,
NISP H -0.1 mag, NIRCam F356W and IRAC 3.6 um +0.1 mag; stellar PHOENIX templates mostly < 0.04 mag).
Because the shift differs between bands, colours (e.g. VIS - H by ~0.5 mag) and fitted parameters changed too.
The grids in `models/` were regenerated with the fixed code (same templates, bands and file format).

## Installation

Clone this repository into a folder, and then do pip install . to install. 

An example of use is available in examples/chi2_testing.ipynb. All the user needs to provide is an array of flux and flux uncertainity, and a list of bands (in SVO filter format, or abbreviated will work if HST/NIRcam filters).

Code is still a work in progress. Contact the author at: thomas.harvey-3@manchester.ac.uk for help, improvements, problems, bugs, complaints etc...


## Fitting and the error model

`StarFit.fit_catalog(fnu=..., efnu=..., bands=...)` fits every template of the chosen libraries to every
object by least squares with one free normalisation per template, and stores `star_chi2`, `star_tnorm`
(NOBJ, NSTAR), `star_min_ix`, `star_min_chi2` and `star_min_chinu`. Bands outside a template's
wavelength range get zero weight for that template (`flux_below_template_range_behaviour`).

Normalisations are non-negative: a template whose least-squares normalisation would be negative gets
`tnorm = 0` and the chi2 of a zero model, since a dwarf cannot have negative flux. This changes the
best template only for objects whose best fit had a negative normalisation (typically low S/N sources);
every other object is unchanged. `allow_negative=True` gives the old unconstrained fit.

The error model follows eazy-py. The fitted data are `fnu*zp` and the variance of band i is
`zp_i^2 * (efnu_i^2 + (sys_err*max(fnu_i, 0))^2 + (tef_i*max(fnu_i, 0))^2)`, with these keyword
arguments, all off by default:

| argument | meaning |
|---|---|
| `zp` | multiplicative zero-point per band (EAZY's `ez.zp`), applied to flux and error; the same as pre-multiplying both |
| `sys_err` | fractional systematic error, positive fluxes only (EAZY's `SYS_ERR`) |
| `min_pc_err`, `min_pc_err_mode` | fractional error floor on positive fluxes, applied before the terms above: `'floor'` is max(efnu, pc*fnu) (EazyRunner's default `fit_min_pc_error`), `'quadrature'` adds pc*fnu in quadrature |
| `template_err` | dwarf template error, like EAZY's TEF: a per-band array, a (NSTAR, NBAND) array, or a callable `f(template_index) -> per-band array` (use `get_template_parameters(i)` to key it on spectral type) |
| `require_full_coverage` | a template that does not cover every band with data gets chi2 = NaN instead of being fitted on fewer bands |

Per-band arrays follow the order of `bands`. Since this version `sys_err` applies only to positive
fluxes, as in EAZY; it used to apply to |fnu|, so fits with `sys_err > 0` and negative fluxes change.
With the defaults the outputs are bit-identical to earlier versions.

Further outputs, per object, for the best template: `star_min_m2lnl` (-2 ln L = chi2 + sum ln(2 pi
sigma_i^2) over the bands it used, sigma in nJy; use it to compare fits made with different error
models), `star_min_logdet` (that sum alone), `star_min_nband` (bands in its chi2) and
`star_min_partial` (True where it used fewer bands than the object has data in, because some lie
outside its wavelength range). `subset` selects objects (rows) and returns their results without
storing them on the instance.

**Fitting what EAZY fitted.** `StarFit.fit_like_eazy(ez, band_map)` takes an `eazy.photoz.PhotoZ`
object after `ez.fit_catalog()` and a dict from EAZY filter number to BDFit band name. It fits the
dwarfs to the data EAZY fitted: `fnu*ext_redden*zp`, errors `efnu_orig*ext_redden*zp` with `SYS_ERR`
added once on positive fluxes, the same objects, bands and `ok_data`. eazy-py's own `fit_phoenix_stars`
adds `SYS_ERR` a second time on top of `ez.efnu`. Milky Way extinction: by default (`mw='eazy'`) the
dwarf templates are unreddened and see the data in the system EAZY's chi2 used (the observed catalogue,
or the catalogue re-reddened by `MW_EBV` when `CAT_HAS_EXTCORR` is set); `mw='behind_dust'` reddens the
dwarf templates by the full `MW_EBV` column instead. With `MW_EBV = 0`, as in the Euclid EazyRunner,
which de-reddens the catalogue per object before EAZY, the two are the same.

It returns the `fit_catalog` results and evaluates both best-fit models under both error models, over
the bands of the best dwarf template's chi2: `bd_chi2` and `gal_chi2_bdweights` (EAZY's `fmodel` under
the dwarf weights, the analogue of eazy's `star_gal_chi2`), and `bd_chi2_eazyweights` and
`gal_chi2_eazyweights` (EAZY's weights, including its template error function at each object's
`zbest`; the latter equals `ez.chi2_best`). Each has a matching `*_m2lnl`, so
`bd_m2lnl - gal_m2lnl_eazyweights` compares each model under its own error model.

```python
band_map = {411: 'NISP.Y', 412: 'NISP.J', 413: 'NISP.H', 410: 'VIS.vis', 18: 'IRAC.I1', 19: 'IRAC.I2'}
res = sf.fit_like_eazy(ez, band_map)
dchi2 = res['bd_chi2'] - res['gal_chi2_bdweights']      # same weights for both models
```

**Test.** `pytest tests/test_eazy_compat.py` checks that default fits are bit-identical to a reference
checkout, each fix and option against an independent calculation, and the EAZY adapter against
`EazyRunner.run_bdfit` and `ez.chi2_best` (the last two need the Euclid scripts and data).


## Empirical ultracool-dwarf libraries

Besides the model atmospheres, BDFit ships two empirical ultracool-dwarf (UCD) template libraries. Each
template is one observed dwarf. They were built for the Euclid Deep Field brown-dwarf work because model
grids get real dwarf colours wrong: Bobcat is ~0.9 mag too bright in Euclid VIS, model J-H is too blue,
and model [3.6]-[4.5] is 0.5-1.2 mag too red at the L/T transition.

| library | templates | types |
|---|---|---|
| `empirical_ucd_v3_synth_raw` | 151 field dwarfs | M6-Y1 |
| `empirical_ucd_sd_v3_synth_raw` | 42 subdwarfs: 17 sd, 13 d/sd, 11 esd, 1 usd | M6-T8 |

The names are those of the v3 "raw" build used by the Euclid analysis. The photometry grids in `models/`
are identical to the grids that analysis reads.

**Sources** (data only; full provenance per template in `models/<library>/<library>_provenance.ecsv`):
- SpeX Prism Library spectra, 0.65-2.5 um, from the SPLAT data directory (104 field, 23 subdwarf
  templates). These are the Kirkpatrick+10 / Burgasser+06 dwarf standards, the d/sd, sd and esd
  standards, and up to four more dwarfs per subtype.
- JWST/NIRSpec PRISM spectra: MAST level-3 fixed-slit spectra of benchmark companions from GO 3670 and
  GO 4668 (19 field, 14 subdwarf), and the spectral standards of Pritchard et al. 2026 (RNAAS 10, 144) in
  their DAWN JWST Archive v4 extractions (6 field, 5 subdwarf).
- Beiler et al. 2024 (ApJ 973, 107) NIRSpec + MIRI spectra of T8-Y1 dwarfs (22 field templates;
  Zenodo 14976898).
- Absolute scale: the object's own parallax where available, otherwise the Sanghi et al. 2024 M_JE(SpT)
  relation (26 of the 42 subdwarfs use the field relation).
- Outside each spectrum's coverage the template is extended. Redward of SpeX (2.5-5.2 um) the donor is a
  measured spectrum: IRTF Spectral Library composites of Gl 406, VB 8 and VB 10 for M6, M7 and M8 (to
  4.1 um, beyond that the shape of the NEXUS M7 spectrum 5105_8738); the GO 3670 fixed-slit spectrum of
  HD 89744 B for M9 and L0, LSPM J0632+5053 B for L1, and the nearest-type GO 3670 / GO 4668 / Beiler+24
  / DAWN JWST Archive spectrum from L2 to T9. Subdwarfs prefer a donor of the same metallicity class.
  Blueward of 0.65 um the extension is ATMO2020, Sonora Bobcat or PHOENIX by Teff.
- The M7 template from NEXUS (5105_8738) has its 2.25-5.2 um part recalibrated to its own NEXUS
  photometry (+0.244 mag at F356W, +0.218 at F444W).

**No ties.** The templates are synthetic photometry of the spectra, with no correction towards an
observed colour locus, no VIS anchor and no IRAC tie. A check of the Euclid Q1 dwarf types behind the
observed colour locus showed that the assigned types are biased late and that the DAWN IRAC catalogue
carries its own point-source losses, so a template tie to either would build those errors into the
templates (Euclid analysis report `docs/reports/2026-11-13_irac_nircam/DR1_LOCUS_TYPECHECK.md`). The
meta columns that record ties (`locus_*`, `irac_tie_*`, `irac_recal_*`, `vis_corr_mag`) are zero for
every template.

**Flux convention.** A template stores F_nu(10 pc) / (R_ref / 10 pc)^2, with R_ref = 0.1 Rsun (grid
attribute `r_ref_rsun`). The observed flux at distance d is `template_grid / scale * (R_ref / d)^2`. A
fitted normalisation `norm` therefore gives the distance through the template's own absolute
magnitude: `d = R_ref / sqrt(norm * scale)`. R_ref is a bookkeeping constant, not a physical radius. The
spectra in `models/<library>/spectra/*.ecsv` hold wav in Angstrom and flux_nu in erg/s/cm2/Hz on this
scale, with the template meta in the ECSV header.

**Meta columns** (`StarFit.template_parameters[library]` and `meta/` in the grid):

| column | meaning |
|---|---|
| `temp` | Teff from SpT: Filippazzo+15 for M6-T9, Kirkpatrick+21 for Y |
| `log_g` | 5.0 (dummy) |
| `met` | '0.0' for field dwarfs, 'sd' for subdwarfs |
| `co` | '' |
| `spt` | numeric SpT: M6 = 6, L0 = 10, T0 = 20, Y0 = 30 |
| `spt_str` | type string; subdwarfs prefixed d/sd, sd, esd or usd |
| `subclass` | field, d/sd, sd, esd or usd |
| `source`, `object_name` | origin of the spectrum |
| `quality`, `quality_snr` | A/B/C grade from the median S/N over 1.0-1.7 um, and that S/N |
| `abs_mag_Y`, `abs_mag_J`, `abs_mag_H`, `abs_mag_IE` | Euclid AB absolute magnitudes at 10 pc |
| `coverage_min_um`, `coverage_max_um` | empirical wavelength coverage |
| `extended_blue`, `extended_red` | whether the spectrum was extended outside that coverage |
| `ext_blue_source`, `ext_red_source` | what was used for each extension |
| `scale_source` | how the absolute scale was set |
| `vis_corr_mag`, `irac_recal_dch1/2`, `locus_tied`, `locus_dYJ/dJH/dIH`, `irac_tied`, `irac_tie_dch1/2` | tie bookkeeping, all zero |
| `r_ref_rsun` | R_ref in Rsun |

**Loading and fitting.** The empirical libraries are not in the default `StarFit` library list; ask for
them by name.

```python
from BDFit import StarFit
sf = StarFit(libraries=['empirical_ucd_v3_synth_raw', 'empirical_ucd_sd_v3_synth_raw'])
sf.fit_catalog(fnu=fnu, efnu=efnu, bands=bands)    # astropy Quantities, as for the model libraries
ix = sf.star_min_ix[0]
phys = sf.get_physical_params(ix, sf.star_tnorm[0, ix])
```

- For these libraries `get_physical_params` returns `distance`, `spt`, `spt_str`, `met`, `template`,
  `abs_mag_Y/J/H` and the implied `app_mag_H`. `mass` and `radius` are `None`.
- `sf.empirical_ucd_summary(library='empirical_ucd_v3_synth_raw', distance_prior='none'|'volume',
  d_max_pc=None)` is optional (the field library is the default). It returns, per object: the best
  template, best SpT and distance; the SpT range within Δχ²; the weighted mean and std of SpT; the
  median distance; and a template-marginalised χ².
- Only the spectra and the photometry grids ship. The resampled spectra that `load_SED` and the
  plotting functions read are made from the shipped spectra on first use.

**Euclid VIS.** Euclid I_E (0.55-0.92 um) always contains a model piece: SpeX starts at 0.65 um and JWST
PRISM at 0.65-1.0 um, although the model part carries only 2-14 % of I_E. The templates give the raw
synthetic I_E of the spectra, which reproduces Pan-STARRS z-y to within 0.04 mag at M7-L2. Observed
Euclid I_E - Y_E colours of dwarfs can differ from these by a few tenths of a magnitude depending on
spectral class, so for Euclid photometry consider adding a per-class offset to the template I_E - H_E,
measured on your own benchmark sample.

**IRAC.** IRAC.I1 / IRAC.I2 are synthetic photometry of the spectra on the standard Spitzer system. The
templates carry no catalogue-specific correction. Catalogue effects such as the DAWN IRAC point-source
losses belong on the data side: fit the catalogue flux against a reference (for example NIRCam F356W /
F444W) as I = kR + c and correct the catalogue, not the templates.

**Caveats.**
- Three JWST spectra from the DAWN JWST Archive, T3 (1747_676), T5 (1180_39095) and T7 (4233_944743), are
  0.33-0.79 mag too blue in H-[3.6] against field dwarfs of their type. They are templates and the
  2.5-5.2 um donors of the SpeX templates at those types. Replacing them did not improve the
  library consistently, so they are kept.
- The T8 template 5105_13038 (DAWN JWST Archive) is 0.46 mag too bright at F356W against its own NEXUS
  NIRCam photometry (relative to F150W).
- Synthetic [3.6]-[4.5] is about 0.2 mag redder than Spitzer photometry for T dwarfs.
- The Sanghi et al. 2024 M_JE(SpT) relation is 0.2-0.4 mag too bright at L6.5-L9 against its own
  parallax sample, so templates of those types scaled by the relation give distances 10-20 % too large.
- In a leave-one-out typing test on Euclid VIS + NISP colours, L0-L4.5 types scatter by 1.58 subtypes
  (rms), worse than the 1.26 of the earlier, VIS-anchored build. The cause has not been found. At M6-M9.5
  the scatter is 0.65 subtypes.
- Subdwarfs are sparse beyond L7. Bands extending beyond 5.2 um (F560W, F770W) hold partial values;
  StarFit masks them by template range.

**Rebuilding.** The spectra are produced by `bd_v2/templates_v3/build_empirical_templates_v3.py --fs-prism
--v3 --variants raw`, which lives in the Euclid analysis scripts, not in this repository; it writes
`templates_v3/pkg_models/<library>/spectra/` and the provenance tables. To rebuild the grids here from the
shipped spectra, delete `models/<library>_photometry_grid.hdf5` and `models/<library>/resampled/`, then
instantiate `StarFit(libraries=[...])`. This resamples the spectra, rewrites `models/<library>.param`
and runs `build_template_grid`; the result matches the shipped grids to better than 1e-4 mag (VISTA
bands to 1e-3 mag, from small differences in the SVO VISTA curves).

The `.param` reader in `build_template_grid` (`Table.read(..., format='ascii', names=['path'])`)
consumes the first line as a header row, so every model library has one template fewer than its `.param`
file lists. The empirical `.param` files start with a `path` header line to avoid this; all 151 + 42
templates load. The model libraries are not changed.

**Test.** `pytest tests/test_empirical_ucd.py` checks that both libraries load with 151 and 42 templates,
their meta and `r_ref_rsun`; that the `.param` files, provenance tables and grids list the same templates;
that the grids equal the Euclid analysis grid where that file is on disk; that all tie columns are zero;
that noise-free photometry of every template is fitted back to that template with χ² ~ 0 and the input
distance; `empirical_ucd_summary()` and `load_SED`; and that rebuilding from the shipped spectra
reproduces the grids.
