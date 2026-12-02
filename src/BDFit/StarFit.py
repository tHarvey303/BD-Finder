import fnmatch
import glob
import gzip
import operator
import os
import re
import shutil
import tarfile
import warnings
import zipfile
from copy import deepcopy
from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import astropy.units as u
import h5py as h5
import matplotlib.patheffects as pe
import numpy as np
import requests
import spectres
from astropy.coordinates import Galactocentric, SkyCoord
from astropy.io import ascii, fits
from astropy.table import Column, Table

# supress astropy runtime warnings
from astropy.utils.exceptions import AstropyWarning
from astroquery.svo_fps import SvoFps
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from numpy.lib.recfunctions import structured_to_unstructured
from scipy.interpolate import RegularGridInterpolator
from tqdm import tqdm

warnings.simplefilter('ignore', category=AstropyWarning)

# np.trapz was renamed np.trapezoid in numpy 2.0
_trapezoid = getattr(np, 'trapezoid', None) or np.trapz


# Path to download models - currently supports Sonora Bobcat, Cholla, Elf Owl, Diamondback and the Low-Z models
file_urls={'sonora_bobcat':["https://zenodo.org/records/5063476/files/spectra_m+0.0.tar.gz?download=1", "https://zenodo.org/records/5063476/files/spectra_m+0.5.tar.gz?download=1", "https://zenodo.org/records/5063476/files/spectra_m-0.5.tar.gz?download=1", "https://zenodo.org/records/5063476/files/spectra_m+0.0_co1.5_g1000nc.tar.gz?download=1", "https://zenodo.org/records/5063476/files/spectra_m+0.0_co0.5_g1000nc.tar.gz?download=1"],
           'sonora_cholla':["https://zenodo.org/records/4450269/files/spectra.tar.gz?download=1"],
           'sonora_diamondback':['https://zenodo.org/records/12735103/files/spectra.zip?download=1'],
           'sonora_elf_owl':['https://zenodo.org/records/10385987/files/output_1300.0_1400.tar.gz?download=1', 'https://zenodo.org/records/10385987/files/output_1600.0_1800.tar.gz?download=1', 'https://zenodo.org/records/10385987/files/output_1900.0_2100.tar.gz?download=1', 'https://zenodo.org/records/10385987/files/output_2200.0_2400.tar.gz?download=1', #Y-type
                            'https://zenodo.org/records/10385821/files/output_1000.0_1200.tar.gz?download=1', 'https://zenodo.org/records/10385821/files/output_575.0_650.tar.gz?download=1', 'https://zenodo.org/records/10385821/files/output_850.0_950.tar.gz?download=1', 'https://zenodo.org/records/10385821/files/output_700.0_800.tar.gz?download=1', # T-type
                            'https://zenodo.org/records/10381250/files/output_275.0_325.0.tar.gz?download=1', 'https://zenodo.org/records/10381250/files/output_350.0_400.0.tar.gz?download=1', 'https://zenodo.org/records/10381250/files/output_425.0_475.0.tar.gz?download=1', 'https://zenodo.org/records/10381250/files/output_500.0_550.0.tar.gz?download=1'], #L-type
           'low-z':['https://dataverse.harvard.edu/api/access/datafile/4571308', 'https://dataverse.harvard.edu/api/access/datafile/4570758'],
           'ATMO2020':['https://perso.ens-lyon.fr/isabelle.baraffe/ATMO2020/ATMO_2020_models.tar.gz'],
           'PHOENIX':['https://zenodo.org/records/17674612/files/FeH+0.5_alpha+0.0_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH+1.0_alpha+0.0_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-0.0_alpha+0.0_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-0.0_alpha+0.2_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-0.0_alpha+0.4_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-0.0_alpha+0.6_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-0.0_alpha+0.8_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-0.0_alpha+1.0_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-0.0_alpha+1.2_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-0.0_alpha-0.2_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-0.5_alpha+0.0_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-0.5_alpha+0.2_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-0.5_alpha+0.4_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-0.5_alpha+0.6_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-0.5_alpha+0.8_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-0.5_alpha+1.0_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-0.5_alpha+1.2_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-0.5_alpha-0.2_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-1.0_alpha+0.0_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-1.0_alpha+0.2_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-1.0_alpha+0.4_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-1.0_alpha+0.6_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-1.0_alpha+0.8_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-1.0_alpha+1.0_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-1.0_alpha+1.2_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-1.0_alpha-0.2_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-1.5_alpha+0.0_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-1.5_alpha+0.2_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-1.5_alpha+0.4_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-1.5_alpha+0.6_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-1.5_alpha+0.8_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-1.5_alpha+1.0_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-1.5_alpha+1.2_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-1.5_alpha-0.2_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-2.0_alpha+0.0_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-2.0_alpha+0.2_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-2.0_alpha+0.4_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-2.0_alpha+0.6_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-2.0_alpha+0.8_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-2.0_alpha+1.0_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-2.0_alpha+1.2_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-2.0_alpha-0.2_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-3.0_alpha+0.0_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-3.0_alpha+0.2_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-3.0_alpha+0.4_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-3.0_alpha+0.6_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-3.0_alpha+0.8_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-3.0_alpha+1.0_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-3.0_alpha+1.2_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-3.0_alpha-0.2_phoenixMedRes_R05000.zip?download=1',
                      'https://zenodo.org/records/17674612/files/FeH-4.0_alpha+0.0_phoenixMedRes_R05000.zip?download=1']}

# Empirical ultracool-dwarf libraries (one template per observed dwarf, built from SpeX Prism
# Library, IRTF Spectral Library and JWST/NIRSpec PRISM spectra; see
# models/<library>/<library>_provenance.ecsv). Their spectra ship with the repository
# (models/<library>/spectra/*.ecsv), so there is nothing to download: 'local' marks them for
# setup_libraries. Templates are stored as F_nu(10 pc) / (R_ref / 10 pc)^2 with
# R_ref = EMPIRICAL_R_REF_RSUN, i.e. the fitted normalisation gives a DISTANCE through the
# template's own absolute magnitude instead of a radius.
# The shipped set is the v3 'raw' build (field dwarfs + subdwarfs): synthetic photometry of the
# spectra, with no colour-locus, VIS or IRAC tie.
EMPIRICAL_LIBRARIES = ('empirical_ucd_v3_synth_raw', 'empirical_ucd_sd_v3_synth_raw')
DEFAULT_EMPIRICAL_LIBRARY = 'empirical_ucd_v3_synth_raw'
EMPIRICAL_R_REF_RSUN = 0.1
for _lib in EMPIRICAL_LIBRARIES:
    file_urls[_lib] = ['local']

evolution_tables = {'sonora_bobcat':["https://zenodo.org/records/5063476/files/evolution_and_photometery.tar.gz?download=1"],
                    'sonora_diamondback':['https://zenodo.org/records/12735103/files/evolution.zip?download=1']}

# in micron
model_wavelength_ranges = {'sonora_elf_owl':(0.6, 15),
                            'sonora_diamondback':(0.3, 250),
                            'sonora_bobcat':(0.4, 50),
                            'sonora_cholla':(0.3, 250),
                            'low-z':(0.1, 99),
                            'ATMO2020':(0.2, 100),
                            'PHOENIX':(0.3, 2.5),
                            # Husser+2013 HiRes: the SAME grid as 'PHOENIX' above, but the
                            # untruncated 0.05-5.5 um version rather than the 0.3-2.5 um
                            # medium-resolution reprocessing. Covering IRAC CH1/CH2 is the
                            # whole point -- it makes the stellar chi2 directly comparable
                            # to a 12-band EAZY chi2 instead of a 10-band one.
                            'PHOENIX_HiRes':(0.05, 5.5),
                            # Empirical UCD templates: 0.30-5.20 um common grid (outside the
                            # empirical coverage of each spectrum the provenance table records
                            # the model / JWST extension used).
                            'empirical_ucd_v3_synth_raw':(0.3, 5.2),
                            'empirical_ucd_sd_v3_synth_raw':(0.3, 5.2)}
# Euclid bands
# "Y", "Blue", "J", "Red", "H", "vis"
# Euclid - NISP
# Paranal - Vista - Z, Y, J, H, Ks


model_parameters = {'sonora_bobcat':{
            'temp':[200, 225, 250, 275, 300, 325, 350, 375, 400, 425, 450, 475, 500, 525, 550, 575, 600, 650, 700, 750, 800, 850, 900, 950, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000, 2100, 2200, 2300, 2400],
            'log_g':[10, 17, 31, 56, 100, 178, 316, 562, 1000, 1780, 3160],
            'met':['-0.5', '0.0', '+0.5'],
            'co':['', 0.5, 1.5]},
        'sonora_cholla':{
            'temp':[500, 550, 600, 650, 700, 750, 800, 850, 900, 950, 1000, 1050, 1100, 1150, 1200, 1250, 1300],
            'log_g':[31, 56, 100, 178, 316, 562, 1000, 1780, 3162],
            'kzz':[2, 4, 7]},
        'sonora_elf_owl':{
            'temp':[275, 300, 325, 350, 375, 400, 425, 450, 475, 500, 525, 550, 575, 600, 650, 700, 750, 800, 850, 900, 950, 1000, 1050, 1100, 1150, 1200, 1250, 1300, 1350, 1400, 1450, 1500, 1550, 1600, 1650, 1700, 1750, 1800, 1850, 1900, 1950, 2000, 2050, 2100, 2150, 2200, 2250, 2300, 2350, 2400],
            'log_g':[10.0, 17.0, 31.0, 56.0, 100.0, 178.0, 316.0, 562.0, 1000.0, 1780.0, 3160.0],
            'met':[-0.5, -1.0, 0.0, 0.5, 0.7, 1.0],
            'kzz':[2.0, 4.0, 7.0, 8.0, 9.0],
            'co':[0.5, 1.0, 1.5, 2.0, 2.5]},
        'sonora_diamondback':{
            'temp':[900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000, 2100, 2200, 2300, 2400],
            'log_g':[31, 100, 316, 1000, 3160],
            'met':['-0.5', '0.0', '+0.5'],
            'co':[1.0],
            'f':['f1', 'f2', 'f3', 'f4', 'f8', 'nc']},
        'low-z':{
            'temp':[500, 550, 600, 650, 700, 750, 800, 850, 900, 950, 1000, 1100, 1200, 1300, 1400, 1500, 1600],
            'log_g':[3.5, 4.0, 4.5, 5.0, 5.25, 6.0],
            'met':['+1.0', '+0.75', '+0.25', '+0.5', '+0.0', '-2.5', '-2.0', '-1.5', '-1.0', '-0.25', '-0.5'],
            'co':[0.85, 0.1, 0.55],
            'kzz':[-1.0, 10.0, 2.0]},
        'ATMO2020':{
            'temp':[200, 250, 300, 350, 400, 450, 500, 660, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000],
            'log_g':[2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5],
            #'kzz':[10, 9, 8, 7, 6, 5, 4, 2],
            'kzz_type':['none', 'weak', 'strong'],
        },
        # PHOENIX synthetic stellar spectra (Husser et al. 2013), medium-resolution reprocessing:
        # https://zenodo.org/records/17674612. This is a stellar (not sub-stellar) atmosphere grid,
        # useful as a contaminant library (stars vs high-z galaxy candidates), not a brown dwarf model.
        # The grid is not fully rectangular (e.g. alpha enhancement and the full temp/log_g range are
        # only available for a subset of metallicities), so combinations are generated as the full outer
        # product here and missing files are skipped during conversion, as is already done for 'low-z'/'ATMO2020'.
        'PHOENIX':{
            'temp':list(range(2300, 7001, 100)) + list(range(7200, 12001, 200)),
            'log_g':[round(0.5 * i, 1) for i in range(13)],
            'met':['-4.0', '-3.0', '-2.0', '-1.5', '-1.0', '-0.5', '-0.0', '+0.5', '+1.0'],
            'alpha':['-0.2', '+0.0', '+0.2', '+0.4', '+0.6', '+0.8', '+1.0', '+1.2'],
        },
        # Same physical grid as 'PHOENIX', pulled from the Goettingen FTP HiRes tree
        # (ftp://phoenix.astro.physik.uni-goettingen.de/HiResFITS/). Only the
        # solar-scaled-alpha metallicity sequence is held locally (9 of the 52
        # [Fe/H]/[alpha/M] directories, 7,560 spectra, 44 GiB), so alpha is fixed
        # at +0.0; the alpha-enhanced directories are not downloaded.
        'PHOENIX_HiRes':{
            'temp':list(range(2300, 7001, 100)) + list(range(7200, 12001, 200)),
            'log_g':[round(0.5 * i, 1) for i in range(13)],
            'met':['-4.0', '-3.0', '-2.0', '-1.5', '-1.0', '-0.5', '-0.0', '+0.5', '+1.0'],
            'alpha':['+0.0'],
        },
        # Empirical UCD libraries are not parameter grids: one template per observed dwarf.
        # 'spt' is numeric spectral type (M6=6, L0=10, T0=20, Y0=30); 'met' is '0.0' for field
        # dwarfs and 'sd' for subdwarfs (d/sd, sd, esd and usd; the class is in the 'subclass' meta).
        # Listed for model_parameter_ranges only; conversion reads the shipped spectra directly
        # (_convert_empirical_templates).
        'empirical_ucd_v3_synth_raw':{
            'spt':[round(6 + 0.5 * i, 1) for i in range(52)],
            'met':['0.0'],
        },
        'empirical_ucd_sd_v3_synth_raw':{
            'spt':[round(6 + 0.5 * i, 1) for i in range(52)],
            'met':['sd'],
        },
}



model_param_names = ["temp", "log_g", "kzz", "met", "co", "f", 'kzz_type', 'alpha']
model_param_dtypes = {
    "temp": float,
    "log_g": float,
    "kzz": float,
    "met": str,
    "co": str,
    "f": str,
    'kzz_type': str,
    'alpha': str,
}

# elf owl
# The parameters included within this grid are effective temperature (Teff), gravity (log(g)), vertical eddy diffusion coefficient (log(Kzz)), atmospheric metallicity ([M/H]), and Carbon-to-Oxygen ratio (C/O).


default_bands = ["ACS_WFC.F435W", "ACS_WFC.F475W", "ACS_WFC.F606W", "ACS_WFC.F625W", "ACS_WFC.F775W", "ACS_WFC.F814W", "ACS_WFC.F850LP",
                "F070W", "F090W", "WFC3_IR.F105W", "WFC3_IR.F110W", "F115W", "WFC3_IR.F125W", "F150W",
                "WFC3_IR.F140W", "F140M", "WFC3_IR.F160W", "F162M", "F182M", "F200W", "F210M", "F250M",
                "F277W", "F300M", "F335M", "F356W", "F360M", "F410M", "F430M",
                "F444W", "F460M", "F480M", "F560W", "F770W",
                "NISP.Y", "NISP.J", "NISP.H", "VIS.vis",
                "VISTA.Z", "VISTA.Y", "VISTA.J", "VISTA.H", "VISTA.Ks", "IRAC.I1", "IRAC.I2",
                "MegaCam.u", "MegaCam.g", "MegaCam.r", "MegaCam.i", "MegaCam.z",
                "HSC.g", "HSC.r", "HSC.i", "HSC.z", "HSC.Y"]

 # "F1000W", "F1130W", "F1280W", "F1500W", "F1800W", "F2100W", "F2550W"]

code_dir = os.path.dirname(os.path.abspath(__file__))


class StarFit:
    def __init__(self, libraries = ["sonora_bobcat", "sonora_cholla", "sonora_elf_owl", 'sonora_diamondback', 'low-z', 'ATMO2020'], library_path='internal', compile_bands='default',
                parameter_overrides={'sonora_cholla':{'model':'sonora_bobcat', 'met':'0.0', 'co':''}, 'sonora_elf_owl':{'model':'sonora_bobcat', 'met':'closest', 'co':'closest'}},
                facilities_to_search={"JWST": ["NIRCam", "MIRI"], "HST": ["ACS", "WFC3"], "Euclid":["NISP", "VIS"], "Paranal":["VIRCam"], "Spitzer":["IRAC"], "CFHT":["MegaCam"], "Subaru":['HSC']}, resample_step=50, constant_R=True, R=300, min_wav=0.3 * u.micron,
                max_wav=12 * u.micron, default_scaling_factor=1e-22, verbose=False):

        '''

        Parameters
        ----------
        library_path : str
            Path to the model libraries. Default is 'models/'.
        libraries : list
            List of model libraries to compile. Default is ["sonora_bobcat", "sonora_cholla", "sonora_elf_owl", 'sonora_diamondback'].
            'PHOENIX' (synthetic stellar, not sub-stellar, spectra; useful as a star/contaminant library) is also
            supported but not included by default, since it is a ~9GB download not needed for brown dwarf fitting.
        compile_bands : list
            List of bands to compile the models for. Default is 'default', which uses the default_bands.
        parameter_overrides : dict
            Dictionary of parameter overrides for specific libraries. Default is {'sonora_cholla':'sonora_bobcat'}. This is used to
            allow estimation of distances/luminosities/masses etc for models without evolutionary tables by linking them to a similar library.
            The matching is done by the model name and the parameter values are taken from the override library. I.e the default is to allow
            Cholla models to be matched to Bobcat models, where we take the M/H 0.0 and solar C/O models from Bobcat when Cholla models are used.
        facilities_to_search : dict
            Dictionary of facilities and instruments to search SVO for filters. Default is {"JWST": ["NIRCam", "MIRI"], "HST": ["ACS", "WFC3_IR"]}.
        resample_step : int
            Wavelength step in Angstrom to resample the models to. Default is 50. Only used if constant_R is False.
        constant_R : bool
            If True, the models will be resampled to a constant resolution. Default is False.
        R : int
            The resolution to resample the models to. Default is 500. Only used if constant_R is True.
        min_wav : astropy Quantity
            Minimum wavelength to include in the models. Default is 0.3 microns.
        max_wav : astropy Quantity
            Maximum wavelength to include in the models. Default is 10 microns.
        default_scaling_factor : float
            Scaling factor to shift the models to reasonable flux ranges. In general use this should not be modified, as changing this
            without also recomputing all photometry may result in incorrectly normalized SEDs, although it is also saved to the HDF5 grids. Default is 1e-22. 
        '''

        if library_path == 'internal':
            self.library_path = os.path.dirname(os.path.dirname(code_dir)) + '/models'
        else:
            self.library_path = library_path

        if verbose:
            print(f'Library path: {self.library_path}')

        if type(libraries) is str:
            libraries = [libraries]

        self.libraries = libraries

        self.band_codes = {}
        self.filter_wavs = {}
        self.filter_ranges = {}
        self.filter_instruments = {}
        self.transmission_profiles = {}
        self.facilities_to_search = facilities_to_search
        self.model_parameters = model_parameters
        self.verbose = verbose

        self.parameter_overrides = parameter_overrides

        self.resample_step = resample_step
        self.constant_R = constant_R
        self.R = R
        self.min_wav = min_wav
        self.max_wav = max_wav
        self.default_scaling_factor = default_scaling_factor

        self.template_grids = {}
        self.template_bands = {}
        self.template_names = {}
        self.template_parameters = {}
        self.template_ranges = {}
        self.scaling_factors = {}
        # r_ref_rsun attribute of empirical libraries (None for model libraries)
        self.template_r_ref = {}
        # (bands, library, zero_below_min_wav) -> band mask. The mask depends only on
        # the filter set and the library, so it is identical for every fitted object.
        self._mask_band_cache = {}

        if compile_bands == 'default':
            self.model_filters = default_bands
        else:
            self.model_filters = compile_bands


        self._fetch_transmission_bandpasses()

        # If compiled data exists, load it. If not, run setup_libraries.

        for library in libraries:
            if not os.path.exists(f"{self.library_path}/{library}_photometry_grid.hdf5"):
                print(f'Compiled {library} photometry not found.')
                if not os.path.exists(f'{self.library_path}/{library}/'):
                    print(f'No {library} models found. Running setup_libraries.')
                    self.setup_libraries(self.library_path, [library])
                self.convert_templates(self.library_path, library)
                self.build_template_grid(self.model_filters, model_versions=[library], model_path=self.library_path)

            self._load_template_grid(self.library_path, library)

        self.combined_libraries = None

        self._build_combined_template_grid(libraries)

        if self.verbose:
            print(f'Total models: {len(self.combined_template_grid.T)}')

    def __repr__(self):
        return f"{self.__class__.__name__}({','.join(self.libraries)})"

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for key, value in self.__dict__.items():
            try:
                setattr(result, key, deepcopy(value, memo))
            except:
                print('deepcopy failed for key:', key)
                breakpoint()
        return result


    def param_abrev(self, param, library):
        if library == 'sonora_bobcat':
            vals = {'temp':'t', 'log_g':'g', 'met':'m', 'co':'co'}
        else:
            raise NotImplementedError(f'Library {library} not supported.')

        return vals[param]


    def select_photometry_table(self, model_idx):
        library, name = self.get_template_name(model_idx)
        parameters = self.get_template_parameters(model_idx)

        info = {}
        # This allows using e.g. sonora bobcat evolution tables for elf owl models.
        if library in self.parameter_overrides.keys():
            overrides = self.parameter_overrides.get(library, {}).copy()
            info_overrides = overrides.copy()
            new_library = overrides['model']
            for parameter, key in overrides.items():
                if 'closest' in key:
                    available_parameters = self.model_parameters[new_library][parameter]
                    if type(available_parameters[0]) is str:
                        # This removes e.g. + from metallcitiy values, and converts '' to 1 e.g. for solar C/O
                        available_parameters_corr = [float(str(i).replace('+', '')) if i != '' else 1 for i in available_parameters]
                    else:
                        available_parameters_corr = available_parameters
                    available_parameters_arr = np.array(available_parameters_corr)
                    closest_pos = np.argmin(np.abs(available_parameters_arr - float(parameters[parameter])))
                    closest = available_parameters[closest_pos]
                    #print(f'Overriding {parameter} from {parameters[parameter]} to {closest}')
                    overrides[parameter] = closest
                    info_overrides[parameter] = available_parameters_arr[closest_pos]

            info['overrides'] = info_overrides

            parameters.update(overrides)
            library = new_library

        if library == 'sonora_bobcat':
            if parameters['co'] not in ['', "b'nan'", 'nan']:
                table_name = f'flux_table_JWST_m+0.0_co{parameters["co"]}'
            else:
                met = parameters["met"]
                if met == '0.0':
                    met = '+0.0'
                table_name = f'flux_table_JWST{met}'
            #print(table_name, parameters['co'])
            path = f'{self.library_path}/{library}_evolution/evolution_and_photometery/photometry_tables/{table_name}'

            # Could use these tables instead?
            #alt_path = f'{self.library_path}/{library}_evolution/evolution_and_photometery/evolution_tables/evo_tables{met}/nc{met}_co1.0_mass_age'
            #tab_col_names = ascii.read(path, format='fixed_width', fast_reader=False, guess=False, delimiter='  ', header_start=1, data_start=2, data_end=2)
            #tab = ascii.read(path, format='basic', fast_reader=False, guess=False, delimiter='\s', header_start=None, data_start=2, names=tab_col_names.colnames)


            tab_col_names = ascii.read(path, format='fixed_width', fast_reader=False, guess=False, delimiter='  ', header_start=4, data_start=5, data_end=5)
            tab = ascii.read(path, format='basic', fast_reader=False, guess=False, delimiter=r'\s', header_start=None, data_start=5, names=tab_col_names.colnames)
            tab['R/Rsun'] = [float(str(i).replace('*', '')) for i in tab['R/Rsun']]
            # Round to avoid having 1201, 1200 be separate values. Rounds to nearest 5 which should be ok.
            tab['Teff'] = np.round(tab['Teff']*2, -1)/2

        elif library == 'ATMO2020':
            if parameters["kzz_type"] == 'none':
                kzz_type = 'CEQ'
            elif parameters["kzz_type"] == 'weak':
                kzz_type = 'NEQ_weak'
            elif parameters["kzz_type"] == 'strong':
                kzz_type = 'NEQ_strong'


            path = f'{self.library_path}/{library}/models/evolutionary_tracks/ATMO_{kzz_type}/JWST_photometry/JWST_phot_NIRCAM_modAB_mean/'
            # folder
            files = glob.glob(f'{path}/*')
            tables = []
            paths = []
            #print(f'Looking for {parameters["temp"]}, {parameters["log_g"]}, {parameters["kzz_type"]}')
            for file in files:
                tab = ascii.read(file)
                min_teff, max_teff = tab['Teff'].min(), tab['Teff'].max()
                min_logg, max_logg = tab['Gravity'].min(), tab['Gravity'].max()
                # round min and max logg to nearest 0.1
                min_logg = np.round(min_logg*10)/10
                max_logg = np.round(max_logg*10)/10

                print(f'Found {min_teff}, {max_teff}, {min_logg}, {max_logg}')

                if parameters['temp'] >= min_teff and parameters['temp'] <= max_teff and parameters['log_g'] >= min_logg and parameters['log_g'] <= max_logg:
                    tables.append(tab)
                    paths.append(file)

            tab = tables
            path = paths

        else:
            return None, None, None
        return tab, path, info


    def interpolate_stellar_parameters(self, teff, logg, mass_interp, radius_interp):
        """
        Interpolate mass and radius for given temperature and log g values
        
        Args:
            teff (float or array): Effective temperature
            logg (float or array): Surface gravity (log g)
            mass_interp: Mass interpolator
            radius_interp: Radius interpolator
            
        Returns:
            tuple: (mass, radius) - Interpolated values
        """
        # Create input points for interpolation
        if np.isscalar(teff) and np.isscalar(logg):
            points = np.array([[teff, logg]])
        else:
            # Handle array inputs
            teff = np.asarray(teff)
            logg = np.asarray(logg)
            if teff.shape != logg.shape:
                raise ValueError("teff and logg must have the same shape")

            # Reshape arrays into points for interpolation
            points = np.column_stack((teff.flatten(), logg.flatten()))

        # Interpolate values
        mass = mass_interp(points)
        radius = radius_interp(points)

        # Reshape back to original shape if needed
        if not np.isscalar(teff):
            mass = mass.reshape(teff.shape)
            radius = radius.reshape(teff.shape)

        return mass, radius


    def plot_model_photometry(self, model_idx, norm, ax, flux_unit=u.nJy, wav_unit=u.um, test_scale = 1, label=None, **kwargs):
        library, name = self.get_template_name(model_idx)
        table, path, info = self.select_photometry_table(model_idx)
        params = self.get_template_parameters(model_idx)


        if table is None:
            return np.nan, np.nan

        if library in self.parameter_overrides.keys():
            params.update(self.parameter_overrides[library])
            new_library = self.parameter_overrides[library]['model']
            library = new_library

        plotted = False

        if library == 'sonora_bobcat':

            possible_bands = [i for i in table.colnames if i not in ['Teff', 'log g', 'mass', 'R/Rsun']]

            temp = float(params['temp'])
            log_g = float(params['log_g'])

            # Find row in table that matches the model parameters (within 25 K and 0.1 dex)
            init_row = table[np.abs(table['Teff'] - temp) < 25]
            row = init_row[np.abs(init_row['log g'] - np.log10(1e2*log_g)) < 0.1]

            if len(init_row) == 0:
                #print(f"No match for {temp} within 25K, available: {np.unique(table['Teff'])}")
                return np.nan, np.nan
            if len(row) == 0:
                #print(f"No match for {np.log10(1e2*log_g)} within 0.1 dex, available: {np.unique(table['log g'])}")
                return np.nan, np.nan


            row = row[0]
            results = self.get_physical_params(model_idx, norm)
            if results is None:
                return np.nan, np.nan

            distance = results['distance']

            for band in possible_bands:
                if band in self.bands_to_fit:
                    wav = self.filter_wavs[band]
                    flux = 10 ** row[band] # mJy
                    # flux is normalized to 10 pc. Move to distance.
                    flux = flux * (10 * u.pc / distance)**2
                    flux *= u.mJy
                    ax.scatter(wav.to(wav_unit).value, test_scale*flux.to(flux_unit).value, marker='s', edgecolor='white', label=label if not plotted else '', **kwargs)
                    plotted = True

        elif library == 'ATMO2020':
            # TEMP

            return None


            results = self.get_physical_params(model_idx, norm)
            if results is None:
                return np.nan, np.nan

            # Need to deal with distances not always matching num(tables) due to not finding a match.
            distance = results['distance']

            #print(distance)

            for pos, tab in enumerate(table):
                temp = float(params['temp'])
                log_g = float(params['log_g'])
                row = tab[np.abs(tab['Teff'] - temp) < 25]
                row = row[np.abs(row['Gravity'] - log_g) < 0.1]
                if len(row) == 0:
                    continue
                elif len(row) > 1:
                    # Find closest in both
                    row = row[np.argmin(np.sqrt((row['Teff'] - temp)**2 + (row['Gravity'] - log_g)**2))]

                if type(row) is Table:
                    row = row[0]

                dis = distance[pos]

                for colname in row.colnames:
                    band = colname.split('-')[-1]

                    if band in self.bands_to_fit:
                        wav = self.filter_wavs[band]
                        mag_vega = row[colname]
                        vega_zp = self.vega_zps[band]
                        flux = 10 ** ((vega_zp - mag_vega) / 2.5) # Jy
                        flux = flux * (10 * u.pc / dis)**2
                        flux *= u.Jy
                        ax.scatter(wav.to(wav_unit).value, test_scale*flux.to(flux_unit).value, marker='s', edgecolor='white', label=label if not plotted else '', **kwargs)
                        plotted = True

        else:
            print(f'Warning! Library {library} not supported for parameter photometry plotting.')
            return None

    def get_params_from_table(self, model_idx, plot_grid=False):
        library, name = self.get_template_name(model_idx)
        table, path, info = self.select_photometry_table(model_idx)
        if table is None:
            return {}

        parameters = self.get_template_parameters(model_idx)

        if library in self.parameter_overrides.keys():
            parameters.update(self.parameter_overrides[library])
            new_library = self.parameter_overrides[library]['model']
            library = new_library

        if library == 'sonora_bobcat':
            colnames = {'temp':'Teff', 'log_g':'log g', 'mass':'mass', 'radius':'R/Rsun'}
            logg = float(parameters['log_g'])
            temp = float(parameters['temp'])

            try:
                [table.rename_column(colnames[key], key) for key in colnames.keys()]
            except:
                pass

            mass_interpolator, radius_interpolator, (temp_unique, logg_unique) = self.create_stellar_interpolator(table)

            if plot_grid:
                filename = os.path.basename(path)
                self.visualize_grid(table, temp_unique, logg_unique, mass_interpolator, radius_interpolator, plot_name=f"{library}_{filename}_mass_radius_grid.png")

            #+2 to convert from cm/s^2 to m/s^2
            mass, radius = self.interpolate_stellar_parameters(temp, np.log10(logg)+2.0, mass_interpolator, radius_interpolator)
            mass = mass[0] * u.Mjupiter
            radius = radius[0] * u.Rsun

            results = {'mass':mass, 'radius':radius}

        elif library == 'ATMO2020':
            colnames = {'temp':'Teff', 'log_g':'Gravity', 'mass':'Mass', 'radius':'Radius', 'luminosity':'Luminosity', 'age':'Age'}
            if type(table) is list:
                # Loop over tables and get estimates for each.
                results = {'mass':[], 'radius':[], 'luminosity':[], 'age':[], 'log_g':[], 'temp':[]}
                if len(table) == 0:
                    return {}

                print(f'Found {len(table)} tables for {name}')
                for tab in table:
                    try:
                        [tab.rename_column(colnames[key], key) for key in colnames.keys()]
                    except Exception as e:
                        print(e)
                        pass

                    # Find row with closest parameters
                    temp = float(parameters['temp'])
                    logg = float(parameters['log_g'])

                    row = tab[np.abs(tab['temp'] - temp) < 25]
                    row = row[np.abs(row['log_g'] - logg) < 0.1]

                    if len(row) == 0:
                        continue
                    elif len(row) > 1:
                       # Find closest in both
                        row = row[np.argmin(np.sqrt((row['temp'] - temp)**2 + (row['log_g'] - logg)**2))]

                    if type(row) is Table:
                        row = row[0]

                    units = {'mass':u.Msun, 'radius':u.Rsun, 'luminosity':u.Lsun, 'age':u.Gyr, 'log_g':u.dimensionless_unscaled, 'temp':u.K}
                    mass = row['mass']
                    radius = row['radius']
                    luminosity = 10**row['luminosity']
                    age = row['age']
                    log_g_row = row['log_g']
                    temp_row = row['temp']
                    #print(f'Mass: {mass}, Radius: {radius}, Luminosity: {luminosity}, Age: {age} for log g: {logg} (row log g: {log_g_row}), temp: {temp} (row temp: {temp_row})')
                    results['mass'].append(mass)
                    results['radius'].append(radius)
                    results['luminosity'].append(luminosity)
                    results['age'].append(age)
                    results['log_g'].append(log_g_row)
                    results['temp'].append(temp_row)

                if len(results['mass']) == 0:
                    return {}

                # Apply units
                for key in results.keys():
                    results[key] = np.array(results[key]) * units[key]


        else:
            print(f'Warning! Library {library} not supported for mass and radius estimates.')
            results = {}

        results['info'] = info

        return results


    def _empirical_physical_params(self, idx, norm):
        '''Distance and spectral type for a template of an empirical library.

        The grid stores F_nu(10 pc) / (R_ref / 10 pc)^2, so the fitted normalisation is
        norm * scale = (R_ref / d)^2 and d = R_ref / sqrt(norm * scale): a distance through
        the template's own absolute magnitude (no radius or evolutionary tracks involved).'''
        library, name = self.get_template_name(idx)
        params = self.get_template_parameters(idx)
        r_ref = (self.template_r_ref.get(library) or EMPIRICAL_R_REF_RSUN) * u.Rsun
        a = float(norm) * float(self.scaling_factors[library])
        distance = (r_ref / np.sqrt(a)).to(u.pc) if a > 0 else np.nan * u.pc
        spt = float(params.get('spt', np.nan))
        results = {'distance': distance, 'spt': spt,
                   'spt_str': str(params.get('spt_str', self._type_from_spt(spt))),
                   'met': str(params.get('met', '')),
                   'template': name, 'mass': None, 'radius': None,
                   'info': {'library': library, 'r_ref_rsun': r_ref.to_value(u.Rsun)}}
        for band in ('Y', 'J', 'H'):
            key = f'abs_mag_{band}'
            if key in params:
                results[key] = float(params[key]) * u.ABmag
        if 'abs_mag_H' in results and np.isfinite(distance.value):
            results['app_mag_H'] = (results['abs_mag_H'].value + 5 * np.log10(distance.to_value(u.pc) / 10.0)) * u.ABmag
        return results

    def get_physical_params(self, idx, norm):
        '''Physical parameters for template idx at fitted normalisation norm. Model libraries:
        mass/radius from evolutionary tables and the implied distance. Empirical libraries
        (EMPIRICAL_LIBRARIES): spt, spt_str, distance and the template absolute magnitudes
        (abs_mag_Y/J/H, Euclid AB) plus the implied apparent H (mass/radius are None).'''
        library, _ = self.get_template_name(idx)
        if library in EMPIRICAL_LIBRARIES:
            return self._empirical_physical_params(idx, norm)
        results = self.get_params_from_table(idx)

        if 'mass' in results.keys() and 'radius' in results.keys():
            mass = results['mass']
            radius = results['radius']
        else:
            return None

        library, name = self.get_template_name(idx)

        # norm is R^2/d^2
        distance = np.sqrt(radius**2 / (norm*self.scaling_factors[library]))
        distance = distance.to(u.pc)

        results['distance'] = distance

        return results

    def _load_template_grid(self, library_path, library):

        with h5.File(f"{library_path}/{library}_photometry_grid.hdf5", 'r') as file:
            self.template_grids[library] = np.array(file['template_grid'][:])
            self.template_bands[library] = list(file.attrs['bands'])
            if not all(filt in self.template_bands[library] for filt in self.model_filters):
            #if self.template_bands[library] != self.model_filters:
                print(f'Warning! Model filters and compiled filters do not match for {library}.')
                print(self.model_filters, type(self.model_filters))
                print('Attempting to add:', [i for i in self.model_filters if i not in self.template_bands[library]])
                file.close()
                if library in EMPIRICAL_LIBRARIES:
                    # Only the spectra of the empirical libraries ship; the new bands need the resampled ones.
                    self._convert_empirical_templates(library_path, library)
                self.build_template_grid(self.model_filters, library, model_path=library_path)
                # The reload sets everything; the file above is closed, so stop here.
                return self._load_template_grid(library_path, library)

            scale = file.attrs['scale']
            self.scaling_factors[library] = scale
            self.template_r_ref[library] = float(file.attrs['r_ref_rsun']) if 'r_ref_rsun' in file.attrs else None

            if 'meta' in file:
                if library not in self.template_parameters.keys():
                    self.template_parameters[library] = {}
                for key in list(file['meta'].keys()):
                    skey = str(key)
                    #print(file['meta'][skey][:])
                    #print(self.template_parameters[library][skey], file['meta'][skey][:])
                    self.template_parameters[library][skey] = file['meta'][skey][:]
                    # parse string metas if needed
                    if any([isinstance(i, bytes) for i in self.template_parameters[library][skey]]):
                        self.template_parameters[library][skey] = [i.decode('utf-8') for i in self.template_parameters[library][skey]]

            if 'range' in file:
                min_wav = file['range']['min_wav'][()]
                max_wav = file['range']['max_wav'][()]
                self.template_ranges[library] = np.array([min_wav, max_wav]).T * u.um
            else:
                self.add_min_max_wavelengths_to_h5(library)

            self.template_names[library] = list(file['names'][:])
            self.template_names[library] = [i.decode('utf-8') for i in self.template_names[library]]

            file.close()

    def _build_combined_template_grid(self, libraries='all'):

        if self.combined_libraries == libraries:
            return self.combined_template_grid

        self.combined_libraries = libraries

        if libraries == 'all':
            libraries = self.libraries

        # get idx of bands in each library to match self.model_filters
        idxs = {}
        for library in libraries:
            assert set(self.model_filters).issubset(self.template_bands[library]), f"Model filters not found in {library} template bands."
            idxs[library] = np.array([self.template_bands[library].index(band) for band in self.model_filters])
            assert len(self.model_filters) == len(idxs[library]), f"Model filters and idxs are different lengths: {len(self.model_filters)} and {len(idxs[library])}"
        # get the template grid for each library
        template_grids = [self.template_grids[library] for library in libraries]
        idxs_order = [idxs[library] for library in libraries]

        # vstack the template grids in the order of self.model_filters
        self.combined_template_grid = np.hstack([template_grid[idx, :] for template_grid, idx in zip(template_grids, idxs_order)])

        # make idx range dictionary
        idx_ranges = {}
        start = 0
        for library in libraries:
            idx_ranges[library] = (start, start+len(self.template_grids[library].T))
            start += len(self.template_grids[library].T)

        self.idx_ranges = idx_ranges

        return self.combined_template_grid

    @staticmethod
    def _type_from_spt(spt):
        '''Spectral-type string from the numeric code used by the empirical libraries
        (M6=6, L0=10, T0=20, Y0=30), e.g. 15.5 -> 'L5.5'.'''
        spt = float(spt)
        if not np.isfinite(spt):
            return ''
        letter = 'M' if spt < 10 else ('L' if spt < 20 else ('T' if spt < 30 else 'Y'))
        return f"{letter}{spt - {'M': 0, 'L': 10, 'T': 20, 'Y': 30}[letter]:.1f}"

    def _type_from_temp(self, temp):
        # TODO: This currently does nothing
        # From Sonora Elf Owl
        temp_range = {'Y':(275, 550), 'T':(575, 1251), 'L':(1275, 2400)}

        for sp_type, (t_min, t_max) in temp_range.items():
            if temp >= t_min and temp <= t_max:
                return sp_type

    def setup_libraries(self, path='sonora_data/', libraries = ["sonora_bobcat", "sonora_cholla", "sonora_elf_owl", 'sonora_diamondback', 'low-z'], urls=file_urls):
        for library in libraries:
            # Ensure the destination folder exists, or create it if not
            new_path = path + f"/{library}/"

            os.makedirs(new_path, exist_ok=True)

            if list(urls.get(library, [])) == ['local']:
                # Shipped with the repository (e.g. the empirical UCD libraries): nothing to fetch.
                if not glob.glob(f"{new_path}/spectra/*.ecsv"):
                    print(f'{library} is a local library but {new_path}spectra/ holds no spectra.')
                continue

            # Fetch the Zenodo metadata for the given repository URL
            for file_url in urls[library]:
                if "?download=1" not in file_url:
                    file_name = 'models.tar.gz'
                else:
                    file_name = file_url.split("/")[-1].replace("?download=1", "")
                # instead get file name provided by download.

                local_file_path = os.path.join(new_path, file_name)
                if not Path(local_file_path).is_file():
                    print(f'{library} files not found. Downloading from Zenodo.')
                    # Download the file
                    response = requests.get(file_url, stream=True)
                    try:
                        file_name = response.headers['Content-Disposition'].split("attachment; filename*=UTF-8''")[-1].replace('attachment; filename=', '')
                    except:
                        file_path = file_url.split("/")[-1]

                    local_file_path = os.path.join(new_path, file_name)

                    if response.status_code == 200:
                        with open(local_file_path, "wb") as file:
                            for chunk in tqdm(response.iter_content(chunk_size=8192), desc=f"Downloading {file_name}", unit="KB"):
                                file.write(chunk)
                        print(f"Downloaded: {file_name}")
                    else:
                        print(f'Failed to download: {file_name} ({response.status_code})')

            print(f"{library} raw files found.")

            # Unpack the downloaded files

            files = glob.glob(new_path+'*.tar.gz') + glob.glob(new_path+'*.zip')

            for file in files:
                if library == 'PHOENIX':
                    # PHOENIX ships as ~50 small zips (one per [Fe/H]/[alpha/M] combination), each
                    # containing uniquely-named spectra. Extract them all flat into new_path rather
                    # than into a separate out_dir per zip (unlike the single-archive libraries below).
                    out_dir = new_path.rstrip('/')
                    with zipfile.ZipFile(file, 'r') as zip_ref:
                        first_member = zip_ref.namelist()[0]
                        if not Path(f'{out_dir}/{first_member}').is_file():
                            zip_ref.extractall(out_dir)
                else:
                    out_dir = file[:-7]
                    if not Path(out_dir+'/').is_dir():
                        if file.endswith('.zip'):
                            with zipfile.ZipFile(file, 'r') as zip_ref:
                                zip_ref.extractall(out_dir)
                        elif file.endswith('.tar.gz'):
                            tar = tarfile.open(file)
                            # extracting file
                            os.makedirs(out_dir+'/', exist_ok=True)
                            tar.extractall(out_dir)
                            tar.close()

                enclosed_files = glob.glob(out_dir+'/*') + glob.glob(out_dir+'/*/*')
                for file in enclosed_files:
                    if file.endswith('.gz') and not Path(file[:-3]).is_file():
                        with gzip.open(file, 'rb') as f_in, open(file[:-3], 'wb') as f_out:
                            shutil.copyfileobj(f_in, f_out)

                # Fix permissions issues
                os.system(f'chmod -R 777 {out_dir}/')

    def _convolve_sed(self, mags, wavs_um, filters, input='mag'):
        '''
        Band-averaged photometry of an SED through each of ``filters``.

        Parameters
        ----------
        mags : Quantity or Column
            The SED as f_nu (``input='flux'``; any flux density per unit frequency, e.g. nJy) or as
            AB magnitudes (``input='mag'``).
        wavs_um : Quantity, Column or array
            Wavelengths of the SED samples (micron if no unit is attached).
        filters : list of str
            Band names (keys of ``self.transmission_profiles``).
        input : str
            'flux' or 'mag'; the output is returned in the same form (flux in the unit of ``mags``).

        The filter curves are treated as photon-counting responses T(lambda), and the band average
        of f_nu is the photon-counting AB convention (Fukugita et al. 1996; as used by eazy, synphot
        and SVO for photon counters):

            <f_nu> = int T(lambda) f_nu(lambda) dlambda / lambda  /  int T(lambda) dlambda / lambda

        which is equivalent to <f_lambda> = int T f_lambda lambda dlambda / int T lambda dlambda
        converted to f_nu at the filter pivot wavelength. Versions before 0.2.0 applied the f_lambda
        weight (T * lambda) to f_nu, which biased the photometry of non-flat SEDs.

        The numerator is integrated over the SED samples inside the filter and the denominator over
        the whole filter curve, so an SED that covers only part of a band is treated as zero outside
        its wavelength range (consistent with ``flux_below_template_range_behaviour='zero'`` in
        ``fit_catalog``). Bands with no overlap give zero flux (or 99 mag).
        '''

        self._fetch_transmission_bandpasses()

        out_unit = mags.unit if input == 'flux' else u.ABmag
        # Plain floats from here on: f_nu in Jy, wavelength in micron.
        fnu = np.asarray(mags.to(u.Jy).value, dtype=float)
        wav_sed = np.asarray(u.Quantity(wavs_um, u.um).to_value(u.um), dtype=float)

        mask = np.isfinite(fnu) & np.isfinite(wav_sed)
        fnu = fnu[mask]
        wav_sed = wav_sed[mask]
        order = np.argsort(wav_sed)
        fnu = fnu[order]
        wav_sed = wav_sed[order]

        mag_band = []
        for filt in filters:
            wav, trans = self.transmission_profiles[filt]
            wav = np.asarray(wav, dtype=float) * 1e-4  # Angstrom -> micron
            trans = np.asarray(trans, dtype=float)
            order = np.argsort(wav)
            wav = wav[order]
            trans = trans[order]

            in_band = (wav_sed < wav[-1]) & (wav_sed > wav[0])

            if not np.any(in_band):
                # No overlap between filter and SED.
                if input == 'flux':
                    mag_bd = 0 * out_unit
                elif input == 'mag':
                    mag_bd = 99 * u.ABmag
            else:
                wav_loop = wav_sed[in_band]
                trans_loop = np.interp(wav_loop, wav, trans)
                # Photon-counting AB convention: <f_nu> = int(T f_nu / lambda) / int(T / lambda)
                trans_int = _trapezoid(trans / wav, wav)
                top_int = _trapezoid(trans_loop * fnu[in_band] / wav_loop, wav_loop)
                flux = (top_int / trans_int) * u.Jy

                if input == 'flux':
                    mag_bd = flux.to(out_unit)
                elif input == 'mag':
                    mag_bd = flux.to(u.ABmag)

            mag_band.append(mag_bd)
        return mag_band

    def _fix_names(self, model_version, model_path='/nvme/scratch/work/tharvey/brown_dwarfs/models/', output_file_name='photometry_grid.hdf5'):
        model_table = Table.read(f'{model_path}/{model_version}.param', format='ascii', delimiter=' ', names=['path'])
        assert len(model_table) > 0, f'No models found in {model_version}.param. Maybe remove the file and try again.'

        names = []
        for pos, row in tqdm(enumerate(model_table), total=len(model_table), desc=f'Building {model_version} template grid'):
            name = row["path"].split("/")[-1]
            names.append(name)

        model_file_name = f'{model_version}_{output_file_name}'

        with h5.File(f'{model_path}/{model_file_name}', 'a') as file:
            file.create_dataset('names', data=names)
            file.close()

    def build_template_grid(self, bands, model_versions=['sonora_bobcat', 'sonora_cholla'], 
            model_path='/nvme/scratch/work/tharvey/brown_dwarfs/models/', overwrite=False, output_file_name='photometry_grid.hdf5'):

        if type(model_versions) == str:
            model_versions = [model_versions]

        for model_version in model_versions:
            model_file_name = f'{model_version}_{output_file_name}'
            file_path = f'{model_path}/{model_file_name}'

            # Check if file exists
            if os.path.isfile(file_path) and not overwrite:
                # Open existing file and get current bands
                with h5.File(file_path, 'r') as file:
                    existing_bands = list(file.attrs['bands'])
                    missing_bands = [band for band in bands if band not in existing_bands]

                    if not missing_bands:
                        print(f'{model_version} template grid already exists with all requested bands. Skipping.')
                        continue

                    print(f'{model_version} template grid exists but missing bands: {missing_bands}. Adding them.')

                    # Get existing data - note dimensions are (nfilters, ntemplates)
                    template_grid = file['template_grid'][:]
                    names = file.attrs.get('names', file['names'][:] if 'names' in file else [])
                    # h5py returns bytes; add_min_max_wavelengths_to_h5 below builds file paths from these
                    names = [i.decode('utf-8') if isinstance(i, bytes) else str(i) for i in names]
                    scale = file.attrs['scale']

                    # Copy meta information
                    metas = {}
                    if 'meta' in file:
                        for key in file['meta']:
                            metas[key] = file['meta'][key][:]
                            # parse string metas if needed
                            if any([isinstance(i, bytes) for i in metas[key]]):
                                metas[key] = [i.decode('utf-8') for i in metas[key]]

                file.close()

                # Read model parameters
                model_table = Table.read(f'{model_path}/{model_version}.param', format='ascii', delimiter=' ', names=['path'])
                assert len(model_table) > 0, f'No models found in {model_version}.param. Maybe remove the file and try again.'
                assert len(model_table) == template_grid.shape[1], f'Number of models ({len(model_table)}) does not match template grid shape ({template_grid.shape[1]})'

                # Create a new combined band list, preserving the order of the input bands
                combined_bands = []
                for band in bands:
                    if band not in combined_bands:
                        combined_bands.append(band)
                for band in existing_bands:
                    if band not in combined_bands:
                        combined_bands.append(band)

                # Create a new template grid with the correct shape (nfilters, ntemplates)
                new_template_grid = np.zeros((len(combined_bands), template_grid.shape[1]), dtype=np.float32)

                # Map old and new band positions
                old_to_new_indices = {i: combined_bands.index(band) for i, band in enumerate(existing_bands)}

                # Copy existing data to the correct positions in the new grid
                for old_idx, new_idx in old_to_new_indices.items():
                    new_template_grid[new_idx] = template_grid[old_idx]

                # Process missing bands
                missing_band_indices = [combined_bands.index(band) for band in missing_bands]

                for i, row in tqdm(enumerate(model_table), total=len(model_table), desc=f'Adding bands to {model_version} template grid'):
                    name = row["path"].split("/")[-1]

                    # Read model spectrum
                    table = Table.read(f'{model_path}/{row["path"]}', names=['wav', 'flux_nu'], format='ascii.ecsv', delimiter=' ', units=[u.AA, u.erg/(u.cm**2*u.s*u.Hz)])
                    table['flux_njy'] = table['flux_nu'].to(u.nJy)*scale

                    # Update meta information if not already present
                    meta_keys_tab = table.meta.keys()
                    for key in meta_keys_tab:
                        if key not in metas:
                            metas[key] = np.full(template_grid.shape[1], np.nan)


                    # Calculate fluxes for missing bands only
                    convolved_fluxes = self._convolve_sed(table['flux_njy'], table['wav'].to(u.um), missing_bands, input='flux')

                    # Place the new fluxes at the correct positions
                    for j, band_idx in enumerate(missing_band_indices):
                        new_template_grid[band_idx, i] = convolved_fluxes[j].value

                # Convert string metas if needed
                for key in metas:
                    if any([isinstance(i, str) for i in metas[key]]):
                        metas[key] = [str(i) for i in metas[key]]

                # Save to file
                with h5.File(file_path, 'w') as file:
                    file.create_dataset('template_grid', data=new_template_grid, compression='gzip')
                    file.attrs['bands'] = combined_bands
                    file.attrs['scale'] = scale
                    if model_version in EMPIRICAL_LIBRARIES:
                        file.attrs['r_ref_rsun'] = EMPIRICAL_R_REF_RSUN

                    file.create_dataset('names', data=names)

                    # Store metadata
                    file.create_group('meta')
                    for key in metas:
                        file['meta'][key] = metas[key]

            else:
                # Original code for creating a new file
                print(f'Creating new {model_version} template grid.')
                models_table = Table()
                names = []

                model_table = Table.read(f'{model_path}/{model_version}.param', format='ascii', delimiter=' ', names=['path'])
                assert len(model_table) > 0, f'No models found in {model_version}.param. Maybe remove the file and try again.'
                metas = {}
                for pos, row in tqdm(enumerate(model_table), total=len(model_table), desc=f'Building {model_version} template grid'):
                    name = row["path"].split("/")[-1]

                    names.append(name)
                    table = Table.read(f'{model_path}/{row["path"]}', names=['wav', 'flux_nu'], format='ascii.ecsv', delimiter=' ', units=[u.AA, u.erg/(u.cm**2*u.s*u.Hz)])
                    table['flux_njy'] = table['flux_nu'].to(u.nJy)*self.default_scaling_factor

                    meta_keys_tab = table.meta.keys()
                    for key in meta_keys_tab:
                        if key not in metas.keys():
                            metas[key] = []
                            if pos > 0:
                                metas[key] = [np.nan]*pos

                    convolved_fluxes = [i.value for i in self._convolve_sed(table['flux_njy'], table['wav'].to(u.um), bands, input='flux')]
                    assert len(convolved_fluxes) == len(bands), f'Convolved fluxes and bands are different lengths: {len(convolved_fluxes)} and {len(bands)}'
                    flux_column = Column(convolved_fluxes, name=name, unit=u.nJy)

                    for key in metas.keys():
                        if key in meta_keys_tab:
                            metas[key].append(table.meta[key])
                        else:
                            metas[key].append(np.nan)

                    models_table.add_column(flux_column)

                for key in metas.keys():
                    if any([isinstance(i, str) for i in metas[key]]):
                        metas[key] = [str(i) for i in metas[key]]

                template_grid = models_table.as_array()
                template_grid = structured_to_unstructured(template_grid, dtype=np.float32)

                if not os.path.exists(model_path):
                    os.makedirs(model_path)

                with h5.File(file_path, 'w') as file:
                    file.create_dataset('template_grid', data=template_grid, compression='gzip')
                    file.attrs['bands'] = bands
                    file.attrs['scale'] = self.default_scaling_factor
                    if model_version in EMPIRICAL_LIBRARIES:
                        # template / scale x (R_ref / d)^2 is the observed flux at distance d
                        file.attrs['r_ref_rsun'] = EMPIRICAL_R_REF_RSUN

                    file.create_dataset('names', data=names)
                    # Stores meta for dataset - temperature, log_g, met, etc. Useful for filtering models, calculating distances, etc.
                    file.create_group('meta')
                    for key in metas.keys():
                        file['meta'][key] = metas[key]


            self.template_grids[model_version] = template_grid
            self.template_bands[model_version] = bands
            self.template_names[model_version] = names
            self.template_parameters[model_version] = {}
            self.add_min_max_wavelengths_to_h5(model_version)

    def _deduplicate_templates(
        self,
        template_grid: np.ndarray,
        tolerance: float = 0.01,
        relative: bool = True
    ) -> Tuple[np.ndarray, Dict[int, List[int]]]:
        """
        Remove duplicate templates from a grid based on photometric similarity.
        
        Args:
            template_grid: numpy array of shape (N, M) where N is number of templates
                        and M is number of photometric datapoints
            tolerance: maximum allowed difference between templates to be considered duplicates
            relative: if True, use relative differences (template1/template2 - 1),
                    if False, use absolute differences
        
        Returns:
            Tuple containing:
            - Deduplicated template grid
            - Dictionary mapping kept template indexes to lists of removed duplicate indexes
        """
        N, M = template_grid.shape
        # Keep track of which templates to keep and their duplicates
        to_keep = np.ones(N, dtype=bool)
        duplicate_map = {}

        # Compare each template with all subsequent templates
        for i in range(N):
            if not to_keep[i]:
                continue

            template1 = template_grid[i]
            duplicates = []

            for j in range(i + 1, N):
                if not to_keep[j]:
                    continue

                template2 = template_grid[j]

                # Calculate differences based on method
                if relative:
                    # Avoid division by zero
                    safe_template2 = np.where(template2 != 0, template2, np.inf)
                    diffs = np.abs(template1/safe_template2 - 1)
                else:
                    diffs = np.abs(template1 - template2)

                # Check if all differences are within tolerance
                if np.all(diffs <= tolerance):
                    to_keep[j] = False
                    duplicates.append(j)

            if duplicates:
                duplicate_map[i] = duplicates

        # Create deduplicated grid
        deduplicated_grid = template_grid[to_keep]

        return deduplicated_grid, duplicate_map

    def _fetch_transmission_bandpasses(self, save_folder: str = 'filters/'):

        if len(self.model_filters) != len(self.band_codes):
            filter_wavs = {}
            filter_instruments = {}
            filter_ranges = {}
            band_codes = {}
            vega_zps = {}

            done_band = False
            for facility in self.facilities_to_search:
                if done_band:
                    break
                for instrument in self.facilities_to_search[facility]:
                    try:
                        svo_table = SvoFps.get_filter_list(
                            facility=facility, instrument=instrument
                        )
                    except FileNotFoundError as e:
                        print(e)
                        continue
                    bands_in_table = [
                        i.split(".")[-1] for i in svo_table["filterID"]
                    ]

                    bands_instruments = [i.split("/")[1] for i in svo_table["filterID"]]
                    for band in self.model_filters:
                        if band in bands_in_table or band in bands_instruments:
                            if band in filter_wavs.keys():
                                if self.verbose:
                                    print(f'Warning! {band} found in multiple instruments. Keeping first, which is {filter_instruments[band]}. Provide instrument.band in dictionary to override this.')

                            else:
                                if band in bands_instruments:
                                    svo_band = band.split(".")[1]
                                    instrument = band.split(".")[0]

                                else:
                                    svo_band = band

                                filter_instruments[band] = instrument

                                mask = (
                                    svo_table["filterID"]
                                    == f"{facility}/{instrument}.{svo_band}"
                                )
                                assert np.sum(mask) == 1, f"Multiple or no profiles found for {facility}/{instrument}.{svo_band}"

                                wav = svo_table[mask]["WavelengthCen"]

                                upper = (
                                    svo_table[mask]["WavelengthCen"]
                                    + svo_table[mask]["FWHM"] / 2.0
                                )[0]
                                lower = (
                                    svo_table[mask]["WavelengthCen"]
                                    - svo_table[mask]["FWHM"] / 2.0
                                )[0]
                                range = (lower, upper) * wav.unit

                                if len(wav) > 1:
                                    raise Exception(
                                        f"Multiple profiles found for {band}"
                                    )

                                filter_wavs[band] = wav[0] * wav.unit

                                band_codes[band] = svo_table[mask]["filterID"][0]

                                filter_ranges[band] = range

                                if svo_table[mask]["MagSys"][0] == "Vega":
                                    vega_zps[band] = svo_table[mask]["ZeroPoint"][0]

            assert len(filter_wavs) == len(self.model_filters), f"Missing filters: {set(self.model_filters) - set(filter_wavs.keys())}"

            self.band_codes = band_codes
            self.filter_wavs = filter_wavs
            self.filter_ranges = filter_ranges
            self.filter_instruments = filter_instruments
            self.pivot = np.array([self.filter_wavs[band].to(u.AA).value for band in self.model_filters])
            self.vega_zps = vega_zps

        for band in self.model_filters:
            if band not in self.transmission_profiles.keys():
                if not os.path.exists(f'{code_dir}/{save_folder}/{band}.csv'):
                    print(f'Fetching {band} transmission profile.')
                    filter_name = self.band_codes[band]
                    filter_profile = SvoFps.get_transmission_data(filter_name)
                    wav = np.array(filter_profile["Wavelength"]) # Angstrom
                    trans = np.array(filter_profile["Transmission"])
                    out = np.vstack((wav, trans)).T
                    if not os.path.exists(f'{code_dir}/{save_folder}'):
                        os.makedirs(f'{code_dir}/{save_folder}')

                    np.savetxt(f'{code_dir}/{save_folder}/{band}.csv', out, delimiter=',', header='Wavelength (Angstrom), Transmission')
                else:
                    wav, trans = np.loadtxt(f'{code_dir}/{save_folder}/{band}.csv', delimiter=',', unpack=True)

                self.transmission_profiles[band] = (wav, trans)

    def model_parameter_ranges(self, model_version='sonora_bobcat'):
        return self.model_parameters[model_version]

    def model_file_extensions(self, model_version='sonora_bobcat'):
        model_ext = {'sonora_bobcat':'', 'sonora_cholla':'.spec', 'sonora_elf_owl':'.nc', 'sonora_diamondback':'.spec', 'low-z':'.txt', 'ATMO2020':'.txt', 'PHOENIX':'.txt', 'PHOENIX_HiRes':'.fits',
                     'empirical_ucd_v3_synth_raw':'.ecsv', 'empirical_ucd_sd_v3_synth_raw':'.ecsv'}

        return model_ext[model_version]

    def _latex_label(self, param):
        self.latex_labels = { 'temp': r'$T_{\rm eff}$', 'log_g': r'$\log g$', 'met': r'$\rm [Fe/H]$', 'kzz': r'$\rm K_{zz}$', 'co': r'$\rm C/O$', 'f':r'$\rm fsed', 'kzz_type': 'Kzz Model: ', 'model': 'Evo. Model: ', 'alpha': r'$\rm [\alpha/M]$', 'spt': 'SpT'}
        return self.latex_labels[param]

    def param_unit(self, param):
        self.units = {'temp': u.K, 'log_g': u.cm/u.s**2, 'met': u.dimensionless_unscaled, 'kzz': u.dimensionless_unscaled, 'co': u.dimensionless_unscaled, 'f':u.dimensionless_unscaled, 'kzz_type': u.dimensionless_unscaled, 'alpha': u.dimensionless_unscaled, 'spt': u.dimensionless_unscaled}
        return self.units[param]

    def convert_templates(self, out_folder='sonora_model/', model_version='bobcat', overwrite=False):

        if model_version in EMPIRICAL_LIBRARIES:
            return self._convert_empirical_templates(out_folder, model_version, overwrite=overwrite)

        model_parameter_ext = self.model_file_extensions(model_version)

        # Count the number of models to convert with extension recurisvely in the file system
        resampled_files = glob.glob(f'{out_folder}/{model_version}/resampled/*_resample.dat', recursive=True)
        all_files = glob.glob(f'{self.library_path}/{model_version}/**/*{model_parameter_ext}', recursive=True)
        files_to_ignore = ['parameter', 'WAVE_']
        all_files = [file for file in all_files if not any([i in file for i in files_to_ignore])]

        all_files = [file for file in all_files if '_resample' not in file]
        all_files = [file for file in all_files if '.gz' not in file and '.tar' not in file and '.zip' not in file]
        all_files = [file for file in all_files if Path(file).is_file()]
        all_file_names = [file.split('/')[-1] for file in all_files]
        npermutations = len(all_files)

        print(f'Total resampled files: {len(resampled_files)}, Left to convert: {np.max([npermutations - len(resampled_files), 0])}')

        count = 0
        processed_files = []
        if os.path.exists(f'{out_folder}/{model_version}.param') and not overwrite:
            # count the number of models already converted
            with open(f'{out_folder}/{model_version}.param', 'r') as f:
                lines = f.readlines()
                count = len(lines)
                print(f'Already converted: {count} models.')
                processed_files = [i.strip() for i in lines]


        if count >= npermutations:
            return

        if model_version == 'sonora_elf_owl':
            # Working out folder name
            possible_files = os.listdir(f'{self.library_path}/{model_version}/')
            possible_files = [i for i in possible_files if os.path.isdir(f'{self.library_path}/{model_version}/{i}')]
            possible_files = [i for i in possible_files if 'resampled' not in i]
            options = [(float(i.split('_')[1]), float(i.split('_')[2])) for i in possible_files]

        if not os.path.exists(f'{out_folder}/{model_version}/resampled/'):
            os.makedirs(f'{out_folder}/{model_version}/resampled/')

        with open(f'{out_folder}/{model_version}.param', 'a') as f:
            for _, params in tqdm(iterate_model_parameters(self.model_parameters, model_version), total=npermutations, desc=f'Converting {model_version} models'):

                temp = params['temp']
                log_g = params['log_g']

                if model_version == 'sonora_bobcat':
                    m = params['met']
                    co = params['co']
                    mname = f'_m+{m}/spectra/' if m == '0.0' and co == '' else f'_m{m}'
                    mname = f'_m+{m}' if co != '' else mname

                    co_name = f'_co{co}' if co != '' else ''
                    co_folder_name = f'{co_name}_g1000nc' if co != '' else ''
                    m = f'+{m}' if co != '' and m == '0.0' else m
                    path = f'{self.library_path}/{model_version}/spectra{mname}{co_folder_name}/'

                    name = f'sp_t{temp}g{log_g}nc_m{m}{co_name}'
                    name_new = f'sp_t{temp}g{log_g}nc_m{m}{co_name}_resample.dat'

                    if f'{model_version}/resampled/{name_new}' in processed_files:
                        all_file_names.remove(name)
                        continue

                    #else:
                    #    print(f'/spectra{mname}{co_folder_name}/{name}')

                    new_path = f'{out_folder}/{model_version}/resampled/{name_new}'
                    if not Path(new_path).is_file() or overwrite:
                        result = self._resample_model(f'{path}/{name}', model_version=model_version, meta=params, new_path=new_path)
                        if result == 'no overlap':
                            all_file_names.remove(name)
                            continue
                        if not result:
                            continue

                elif model_version == 'sonora_cholla':
                    kzz = params['kzz']
                    name = f'{temp}K_{log_g}g_logkzz{kzz}.spec'
                    path = f'{self.library_path}/{model_version}/spectra/spectra_files/'
                    name_new = f'{temp}K_{log_g}g_logkzz{kzz}_resample.dat'

                    if f'{model_version}/resampled/{name_new}' in processed_files:
                        all_file_names.remove(name)
                        continue

                    new_path = f'{out_folder}/{model_version}/resampled/{name_new}'

                    if not Path(new_path).is_file() or overwrite:
                        result = self._resample_model(f'{path}/{name}', model_version=model_version, meta=params, new_path=new_path)
                        if result == 'no overlap':
                            all_file_names.remove(name)
                            continue
                        if not result:
                            continue

                elif model_version == 'sonora_elf_owl':
                    m = params['met']
                    co = params['co']
                    kzz = params['kzz']

                    for i in options:
                        if temp >= i[0] and temp <= i[1]:
                            temp_low, temp_high = i
                            if temp_high> 550: # i hate inconsistent file naming
                                temp_high = int(temp_high)
                            break

                    path = f'{self.library_path}/{model_version}/output_{temp_low}_{temp_high}/'
                    name = f'spectra_logzz_{kzz}_teff_{float(temp)}_grav_{log_g}_mh_{m}_co_{float(co)}.nc'
                    name_new = f'spectra_logzz_{kzz}_teff_{float(temp)}_grav_{log_g}_mh_{m}_co_{float(co)}_resample.dat'
                    new_path = f'{out_folder}/{model_version}/resampled/{name_new}'

                    if f'{model_version}/resampled/{name_new}' in processed_files:
                        all_file_names.remove(name)
                        continue

                    if not Path(new_path).is_file() or overwrite:
                        result = self._resample_model(f'{path}/{name}', model_version=model_version, meta=params, new_path=new_path)
                        if result == 'no overlap':
                            all_file_names.remove(name)
                            continue
                        if not result:
                            continue

                elif model_version == 'sonora_diamondback':
                    m = params['met']
                    co = params['co']
                    fi = params['f']


                    name = f't{temp}g{log_g}{fi}_m{m}_co{co}.spec'
                    path = f'{self.library_path}/{model_version}/spec/spectra/'
                    name_new = f't{temp}g{log_g}{fi}_m{m}_co{co}_resample.dat'
                    new_path = f'{out_folder}/{model_version}/resampled/{name_new}'

                    if f'{model_version}/resampled/{name_new}' in processed_files:
                        all_file_names.remove(name)
                        continue

                    if not Path(new_path).is_file() or overwrite:
                        result = self._resample_model(f'{path}/{name}', model_version=model_version, meta=params, new_path=new_path)
                        if result == 'no overlap':
                            all_file_names.remove(name)
                            continue
                        if not result:
                            continue

                elif model_version == 'low-z':
                    m = params['met']
                    co = params['co']
                    kzz = params['kzz']
                    name = f'LOW_Z_BD_GRID_CLEAR_Teff_{float(temp)}_logg_{float(log_g)}_logZ_{m}_CtoO_{co}_logKzz_{kzz}_spec.txt'
                    path = f'{self.library_path}/{model_version}/models/models/'
                    name_new = name[:-4]+'_resample.dat'

                    if f'{model_version}/resampled/{name_new}' in processed_files:
                        all_file_names.remove(name)
                        continue

                    new_path = f'{out_folder}/{model_version}/resampled/{name_new}'
                    if not Path(new_path).is_file() or overwrite:
                        result = self._resample_model(f'{path}/{name}', model_version=model_version, resample=False, meta=params, new_path=new_path)
                        if result == 'no overlap':
                            all_file_names.remove(name)
                            continue
                        if not result:
                            print('no result')
                            continue
                        print(result)

                elif model_version == 'ATMO2020':
                    kzz_type = params['kzz_type']
                    if kzz_type == 'none':
                        folder = 'CEQ'
                    elif kzz_type == 'weak':
                        folder = 'NEQ_weak'
                    elif kzz_type == 'strong':
                        folder = 'NEQ_strong'

                    path = f'{self.library_path}/{model_version}/models/atmosphere_models/{folder}_spectra/'
                    name = f'spec_T{int(temp)}_lg{log_g}_{folder}.txt'
                    name_new = f'spec_T{int(temp)}_lg{log_g}_{folder}_resample.dat'

                    if f'{model_version}/resampled/{name_new}' in processed_files:
                        all_file_names.remove(name)
                        continue

                    new_path = f'{out_folder}/{model_version}/resampled/{name_new}'
                    if not Path(new_path).is_file() or overwrite:
                        result = self._resample_model(f'{path}/{name}', model_version=model_version, meta=params, new_path=new_path)
                        if result == 'no overlap':
                            all_file_names.remove(name)
                            continue
                        if not result:
                            continue

                elif model_version == 'PHOENIX_HiRes':
                    met = params['met']

                    # Held flat, like the MedRes 'PHOENIX' library above: the file
                    # name embeds log g and [Fe/H] with their signs
                    # (lte03100-4.50-0.0...), so names are unique across the whole
                    # grid and no per-[Fe/H] subfolder is needed.
                    path = f'{self.library_path}/{model_version}/'
                    name = f'lte{int(temp):05d}-{float(log_g):.2f}{met}.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits'
                    name_new = name.replace('.fits', '_resample.dat')

                    if f'{model_version}/resampled/{name_new}' in processed_files:
                        all_file_names.remove(name)
                        continue

                    new_path = f'{out_folder}/{model_version}/resampled/{name_new}'
                    if not Path(new_path).is_file() or overwrite:
                        result = self._resample_model(f'{path}/{name}', model_version=model_version, meta=params, new_path=new_path)
                        if result == 'no overlap':
                            all_file_names.remove(name)
                            continue
                        if not result:
                            continue

                elif model_version == 'PHOENIX':
                    met = params['met']
                    alpha = params['alpha']

                    # Extracted flat by setup_libraries (see comment there); files are uniquely named
                    # across the whole grid so no per-[Fe/H]/[alpha/M] subfolder is needed.
                    path = f'{self.library_path}/{model_version}/'
                    name = f'LTE_T{int(temp):05d}_logg{float(log_g):.2f}_FeH{met}_alpha{alpha}_phoenixMedRes_R05000.txt'
                    name_new = name.replace('.txt', '_resample.dat')

                    if f'{model_version}/resampled/{name_new}' in processed_files:
                        all_file_names.remove(name)
                        continue

                    new_path = f'{out_folder}/{model_version}/resampled/{name_new}'
                    if not Path(new_path).is_file() or overwrite:
                        result = self._resample_model(f'{path}/{name}', model_version=model_version, meta=params, new_path=new_path)
                        if result == 'no overlap':
                            all_file_names.remove(name)
                            continue
                        if not result:
                            continue

                else:
                    raise Exception(f'Unknown model version: {model_version}')

                if f'{model_version}/resampled/{name_new}' not in processed_files:
                    f.writelines(f'{model_version}/resampled/{name_new}\n')
                if name in all_file_names:
                    all_file_names.remove(name)
                count += 1

        if len(all_file_names) > 0:
            for file in all_file_names:
                if self.verbose:
                    print('Failed to convert:', file)

        if model_version not in ['ATMO2020', 'low-z', 'PHOENIX', 'PHOENIX_HiRes']:
            assert len(all_file_names) == 0, f'Failed to convert {len(all_file_names)} models.'

    def _convert_empirical_templates(self, out_folder, model_version, overwrite=False):
        '''Resample the shipped empirical spectra (models/<lib>/spectra/<name>.ecsv, wav in
        Angstrom, flux_nu in erg/s/cm2/Hz with the template metadata in the ECSV header) onto the
        package wavelength sampling and (re)write <lib>.param. Template order follows the
        provenance table models/<lib>/<lib>_provenance.ecsv when present.'''
        src = f'{self.library_path}/{model_version}/spectra'
        prov_path = f'{self.library_path}/{model_version}/{model_version}_provenance.ecsv'
        if os.path.exists(prov_path):
            names = [str(i) for i in Table.read(prov_path, format='ascii.ecsv')['name']]
        else:
            names = sorted(Path(i).stem for i in glob.glob(f'{src}/*.ecsv'))
        assert len(names) > 0, f'No empirical spectra found in {src}'
        os.makedirs(f'{out_folder}/{model_version}/resampled/', exist_ok=True)
        lines = []
        for name in tqdm(names, desc=f'Converting {model_version} templates', disable=not self.verbose):
            new_path = f'{out_folder}/{model_version}/resampled/{name}_resample.dat'
            if overwrite or not Path(new_path).is_file():
                meta = dict(Table.read(f'{src}/{name}.ecsv', format='ascii.ecsv').meta)
                result = self._resample_model(f'{src}/{name}.ecsv', model_version=model_version, meta=meta, new_path=new_path)
                assert result is True, f'Failed to resample {name}: {result}'
            lines.append(f'{model_version}/resampled/{name}_resample.dat\n')
        with open(f'{out_folder}/{model_version}.param', 'w') as f:
            # build_template_grid reads .param files with Table.read(format='ascii', names=['path']),
            # which consumes the first line as a header row, so write an explicit header line
            # (the model-library .param files lose their first template this way).
            f.write('path\n')
            f.writelines(lines)

    def clear_resampled_models(self, model_version='sonora_bobcat'):
        model_file_ext = self.model_file_extensions(model_version)
        resampled_files = glob.glob(f'{self.library_path}/{model_version}/**/*_resample.dat', recursive=True)
        for file in resampled_files:
            os.remove(file)

    def _resample_model(self, path, model_version, resample=True, meta={}, new_path=''):
        try:
            if model_version == 'sonora_bobcat':
                with(open(path, 'r')) as f:
                    table = Table.read(path, format='ascii', data_start=2, header_start=None, guess=False, fast_reader=False, names=['microns', 'Flux (erg/cm^2/s/Hz)'], units=[u.micron, u.erg/(u.cm**2*u.s*u.Hz)])
            elif model_version == 'sonora_cholla':
                table = Table.read(path, format='ascii', data_start=2, header_start=None, guess=False, delimiter=r'\s', fast_reader=False, names=['microns', 'Watt/m2/m'], units=[u.micron, u.watt/(u.m**2*u.m)])
                table['Flux (erg/cm^2/s/Hz)'] = table['Watt/m2/m'].to(u.erg/(u.cm**2*u.s*u.Hz), equivalencies=u.spectral_density(table['microns'].data*table['microns'].unit))
            elif model_version == 'sonora_elf_owl':
                import xarray
                ds = xarray.load_dataset(path)
                wav = ds['wavelength'].data * u.micron
                flux = ds['flux'].data * u.erg/u.cm**2/u.s/u.cm # erg/cm^2/s/cm
                flux = flux.to(u.erg/u.cm**2/u.s/u.Hz, equivalencies=u.spectral_density(wav))
                wav = wav.to(u.micron)
                table = Table([wav, flux], names=['microns', 'Flux (erg/cm^2/s/Hz)'])
            elif model_version == 'sonora_diamondback':
                table = Table.read(path, format='ascii', data_start=3, header_start=None, guess=False, delimiter=r'\s', fast_reader=False, names=['microns', 'Watt/m2/m'], units=[u.micron, u.watt/(u.m**2*u.m)])
                table['Flux (erg/cm^2/s/Hz)'] = table['Watt/m2/m'].to(u.erg/(u.cm**2*u.s*u.Hz), equivalencies=u.spectral_density(table['microns'].data*table['microns'].unit))
            elif model_version == 'low-z':
                table = Table.read(path, format='ascii', data_start=1, header_start=None, guess=False, delimiter=r'\s', fast_reader=False, names=['microns', 'Watt/m2/m'], units=[u.micron, u.watt/(u.m**2*u.m)])
                table['Flux (erg/cm^2/s/Hz)'] = table['Watt/m2/m'].to(u.erg/(u.cm**2*u.s*u.Hz), equivalencies=u.spectral_density(table['microns'].data*table['microns'].unit))
            elif model_version == 'ATMO2020':
                table = Table.read(path, format='ascii', data_start=1, header_start=None, guess=False, delimiter=r'\s', fast_reader=False, names=['microns', 'Watt/m2/m'], units=[u.micron, u.watt/(u.m**2*u.m)])
                table['Flux (erg/cm^2/s/Hz)'] = table['Watt/m2/m'].to(u.erg/(u.cm**2*u.s*u.Hz), equivalencies=u.spectral_density(table['microns'].data*table['microns'].unit))
            elif model_version == 'PHOENIX_HiRes':
                # Flux-only spectra (BUNIT = erg/s/cm^2/cm) sharing a single
                # 1,569,128-point wavelength axis in WAVE_*.fits, in vacuum Angstrom.
                # The wavelength file is read once and cached -- re-reading it per
                # spectrum would dominate the conversion of 7,560 models.
                wav_cache = self.__dict__.get('_phoenix_hires_wave')
                if wav_cache is None:
                    wave_path = f'{self.library_path}/PHOENIX_HiRes/WAVE_PHOENIX-ACES-AGSS-COND-2011.fits'
                    wav_cache = np.asarray(fits.getdata(wave_path), dtype=np.float64)
                    self._phoenix_hires_wave = wav_cache
                flux_cm = np.asarray(fits.getdata(path), dtype=np.float64)
                if flux_cm.shape != wav_cache.shape:
                    raise ValueError(
                        f'PHOENIX_HiRes wavelength/flux length mismatch for {path}: '
                        f'{flux_cm.shape} vs {wav_cache.shape}')
                wav = wav_cache * u.AA
                flux = (flux_cm * u.erg/u.s/u.cm**2/u.cm).to(
                    u.erg/(u.cm**2*u.s*u.Hz), equivalencies=u.spectral_density(wav))
                table = Table([wav.to(u.micron), flux], names=['microns', 'Flux (erg/cm^2/s/Hz)'])
            elif model_version in EMPIRICAL_LIBRARIES:
                # Already F_nu on a log grid (see _convert_empirical_templates).
                raw = Table.read(path, format='ascii.ecsv')
                wav = raw['wav'].quantity.to(u.micron)
                flux = raw['flux_nu'].quantity.to(u.erg/(u.cm**2*u.s*u.Hz))
                table = Table([wav, flux], names=['microns', 'Flux (erg/cm^2/s/Hz)'])
            elif model_version == 'PHOENIX':
                # Two leading '#' comment lines are stripped automatically by the ascii reader.
                table = Table.read(path, format='ascii', data_start=0, header_start=None, guess=False, delimiter='\t', fast_reader=False, names=['nanometers', 'Flux (erg/cm^2/s/nm)'], units=[u.nm, u.erg/(u.cm**2*u.s*u.nm)])
                table['microns'] = table['nanometers'].to(u.micron)
                table['Flux (erg/cm^2/s/Hz)'] = table['Flux (erg/cm^2/s/nm)'].to(u.erg/(u.cm**2*u.s*u.Hz), equivalencies=u.spectral_density(table['nanometers'].data*table['nanometers'].unit))

        except FileNotFoundError:
            #if self.verbose:
            #print(f'File not found: {path}')
            return False

        table['wav'] = table['microns'].to(u.AA)
        table.sort('wav')
        table_order = table['wav', 'Flux (erg/cm^2/s/Hz)']
        table_order = table_order[(table['wav'] > self.min_wav) & (table['wav'] < self.max_wav)]
        if len(table_order) == 0:
            if self.verbose:
                print('No overlap with filter range.')
            return 'no overlap'


        new_table = Table()

        if resample:
            if self.constant_R:
                new_disp_grid = self._generate_wav_sampling([table_order['wav'].max()], table_order['wav'].min()) * u.AA
            else:
                new_disp_grid = np.arange(table_order['wav'].min(), table_order['wav'].max(), self.resample_step) * u.AA

            fluxes = spectres.spectres(new_disp_grid.to(u.AA).value, table_order['wav'].to(u.AA).value, table_order['Flux (erg/cm^2/s/Hz)'].value, fill=np.nan, verbose=False)

            new_table['wav'] = new_disp_grid
            new_table['flux_nu'] = fluxes * u.erg/(u.cm**2*u.s*u.Hz)

        else:
            new_table['wav'] = table_order['wav']
            new_table['flux_nu'] = table_order['Flux (erg/cm^2/s/Hz)']

        #header = [i.replace(',', '') for i in header.split(' ') if i not in ['', '\n', ' ', '(MKS),']]
        #new_table.meta = {header[i+len(header)//2]:header[i] for i in range(len(header)//2)}

        if meta != {}:
            new_table.meta = meta

        ext = self.model_file_extensions(model_version)
        if path.endswith(ext):
            path = path[:-len(ext)]

        if new_path == '':
            new_path=path+'_resample.dat'

        new_table.write(new_path, format='ascii.ecsv', overwrite=True)
        return True

    def _generate_wav_sampling(self, max_wavs, min_wav=1):
        if type(self.R) not in [list, np.ndarray]:
            R = [self.R]
        else:
            R = self.R
        # Generate the desired wavelength sampling.
        x = [min_wav]

        for i in range(len(R)):
            if i == len(R)-1 or R[i] > R[i+1]:
                while x[-1] < max_wavs[i]:
                    x.append(x[-1]*(1.+0.5/R[i]))

            else:
                while x[-1]*(1.+0.5/R[i]) < max_wavs[i]:
                    x.append(x[-1]*(1.+0.5/R[i]))

        return np.array(x)

    def _fit_lsq(self, template_grid, filter_mask=None, subset=None, sys_err=None, apply_extcorr=False):
        '''Legacy entry point of the least-squares fit, kept for old scripts.

        This used to be a separate, un-masked port of eazy-py's ``fit_phoenix_stars``. It computed the
        systematic term as ``sys_err**max(fnu, 0)`` (a typo for ``sys_err*max(fnu, 0)``), and its subset
        branch used ``sys_err*fnu`` without the positive-flux clip. Nothing in BDFit or the Euclid scripts
        calls it (fit_catalog uses _fit_lsq_mask), so it now delegates to _fit_lsq_mask without template
        band masking. ``filter_mask`` and ``apply_extcorr`` were never used and are ignored.
        '''
        return self._fit_lsq_mask(template_grid, filter_mask=None, subset=subset, sys_err=sys_err)

    def _fit_lsq_mask(self, template_grid, filter_mask=None, subset=None, sys_err=None, apply_extcorr=False,
                      template_err=None, require_full_coverage=False, allow_negative=False):
        '''Least-squares normalisation and chi2 of every template for every object.

        Uses self.fnu, self.efnu, self.ok_data and self.zp as set by fit_catalog. The fitted data are
        fnu*zp, and the variance of band i is

            sigma_i^2 = zp_i^2 * (efnu_i^2 + (sys_err*max(fnu_i, 0))^2 + (tef_i*max(fnu_i, 0))^2)

        as in eazy-py (set_sys_err(positive=True) plus the template error function). tef is
        ``template_err``: None, a per-band array (NFILT,), or a per-template array (NSTAR, NFILT).
        Bands with no data (~ok_data) and bands outside a template's wavelength range
        (filter_mask == 0) get zero weight. With require_full_coverage, a template that does not
        cover every band an object has data in gets chi2 = NaN for that object.

        ``subset`` selects objects (rows), not templates. Results for a subset are returned but not
        stored on the instance.

        Normalisations are non-negative by default: a template whose least-squares normalisation is
        negative is set to 0 (the constrained optimum for a single template), so its chi2 is that of
        a zero model. ``allow_negative=True`` restores the unconstrained fit.
        '''
        sys_err = sys_err or 0.0
        star_flux = np.array(template_grid).T
        self.NSTAR = star_flux.shape[1]

        zp_full = np.broadcast_to(self.zp, self.fnu.shape)
        fnu = self.fnu.copy() if subset is None else self.fnu[subset].copy()
        efnu = self.efnu.copy() if subset is None else self.efnu[subset].copy()
        ok_mask = self.ok_data if subset is None else self.ok_data[subset]
        zp = zp_full if subset is None else zp_full[subset]

        fnu[~ok_mask] = -99
        efnu[~ok_mask] = -99

        # Systematic and template-error terms apply to positive fluxes only, as in EAZY.
        fpos = np.maximum(fnu, 0.)
        bad = (~ok_mask) | (efnu <= 0)

        tef_band = tef_tmpl = None
        if template_err is not None:
            template_err = np.asarray(template_err, dtype=float)
            if template_err.ndim == 1:
                tef_band = template_err
            else:
                tef_tmpl = template_err
                assert tef_tmpl.shape == (self.NSTAR, fnu.shape[1]), \
                    f'template_err must be (NSTAR, NFILT) = {(self.NSTAR, fnu.shape[1])}, got {tef_tmpl.shape}'

        # Base variance (before zp scaling) and weights. The default path (no template error)
        # keeps the original operation order so default results are bit-identical.
        _base_var = efnu**2 + (sys_err * fpos)**2
        if tef_band is not None:
            _base_var = _base_var + (tef_band[None, :] * fpos)**2
        with np.errstate(divide='ignore', invalid='ignore'):
            _base_wht = 1.0 / _base_var
        _base_wht /= zp**2
        _base_wht[bad] = 0.0

        template_mask = filter_mask.T if filter_mask is not None else None

        # Chi-squared calculation
        star_chi2 = np.zeros((fnu.shape[0], self.NSTAR), dtype=np.float32)
        star_tnorm = np.zeros((fnu.shape[0], self.NSTAR), dtype=np.float32)

        for i in tqdm(range(self.NSTAR), desc='Calculating chi2 for all templates...', disable=not self.verbose):
            if tef_tmpl is None:
                wht_i = _base_wht.copy()
            else:
                with np.errstate(divide='ignore', invalid='ignore'):
                    wht_i = 1.0 / (_base_var + (tef_tmpl[i][None, :] * fpos)**2)
                wht_i /= zp**2
                wht_i[bad] = 0.0
            # Apply template-specific mask safely
            if template_mask is not None:
                wht_i[:, template_mask[:, i] == 0] = 0.0

            # Compute normalizations for this specific template
            num_i = np.sum(fnu * zp * wht_i * star_flux[:, i], axis=1)
            den_i = np.sum(wht_i * star_flux[:, i]**2, axis=1)

            # Safe division
            valid_den = den_i > 0
            star_tnorm_i = np.full(den_i.shape, np.nan)
            star_tnorm_i[valid_den] = num_i[valid_den] / den_i[valid_den]
            if not allow_negative:
                # a dwarf cannot have negative flux: clip to the constrained optimum (NaN stays NaN)
                star_tnorm_i[star_tnorm_i < 0] = 0.0

            if np.isnan(star_tnorm_i).all():
                star_chi2[:, i] = np.nan
                continue

            _m = star_tnorm_i[:, np.newaxis] * star_flux[:, i]

            star_tnorm[:, i] = star_tnorm_i
            star_chi2[:, i] = np.sum((fnu * zp - _m)**2 * wht_i, axis=1)

            if require_full_coverage and template_mask is not None:
                uncovered = (ok_mask & (template_mask[:, i] == 0)[None, :]).any(axis=1)
                star_chi2[uncovered, i] = np.nan
                star_tnorm[uncovered, i] = np.nan

        # Handle NaN rows
        nan_rows = np.all(np.isnan(star_chi2), axis=1)
        star_min_ix = np.full(star_chi2.shape[0], -1, dtype=int)

        # Compute nanargmin only for valid rows
        valid_rows = ~nan_rows
        if np.any(valid_rows):  # Check if there are any valid rows
            star_min_ix[valid_rows] = np.nanargmin(star_chi2[valid_rows], axis=1)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN rows -> NaN
                star_min_chi2 = np.nanmin(star_chi2, axis=1)
        else:
            # If all rows are invalid, set everything to NaN
            star_min_chi2 = np.full(star_chi2.shape[0], np.nan)

        # DOF = bands that actually carried weight in the best fit, minus the
        # normalisation. A band the template doesn't cover only drops out if the
        # source had data there, so count the overlap rather than subtracting every
        # template-masked band from nusefilt (which double counts no-data bands).
        used = ok_mask.copy()
        if filter_mask is not None:
            used &= filter_mask[star_min_ix, :] != 0
        dof = used.sum(axis=1) - 1
        dof = np.maximum(dof, 1)  # Ensure we don't divide by zero
        star_min_chinu = star_min_chi2 / dof

        # Per-object quantities of the best template: bands used, their weights, and
        # -2 ln L = chi2 + sum_i ln(2 pi sigma_i^2) over those bands (sigma in nJy, in the
        # zp-scaled system), so fits with different error budgets can be compared.
        used[~valid_rows] = False
        if tef_tmpl is None:
            best_wht = _base_wht
        else:
            best_tef = tef_tmpl[np.where(valid_rows, star_min_ix, 0)]
            with np.errstate(divide='ignore', invalid='ignore'):
                best_wht = 1.0 / (_base_var + (best_tef * fpos)**2)
            best_wht /= zp**2
            best_wht[bad] = 0.0
        best_wht = np.where(used, best_wht, 0.0)
        with np.errstate(divide='ignore', invalid='ignore'):
            log_var = np.where(used, np.log(2 * np.pi / np.where(used, best_wht, 1.0)), 0.0)
        star_min_logdet = log_var.sum(axis=1)
        star_min_logdet[~valid_rows] = np.nan
        star_min_m2lnl = star_min_chi2.astype(float) + star_min_logdet
        star_min_nband = used.sum(axis=1)
        star_min_partial = valid_rows & (star_min_nband < ok_mask.sum(axis=1))

        result = dict(
            subset = subset,
            star_tnorm = star_tnorm,
            star_chi2 = star_chi2,
            star_min_ix = star_min_ix,
            star_min_chi2 = star_min_chi2,
            star_min_chinu = star_min_chinu,
            star_min_m2lnl = star_min_m2lnl,
            star_min_logdet = star_min_logdet,
            star_min_nband = star_min_nband,
            star_min_partial = star_min_partial,
            star_min_weights = best_wht,
            star_min_bandmask = used,
        )

        if subset is None:
            # Set attributes
            for key, value in result.items():
                if key != 'subset':
                    setattr(self, key, value)

        return result

    def _catalogue_mask_bands(self, bands, library, zero_below_min_wav=True):
        '''

        Makes a 2D mask for the template grid to avoid fitting bands which fully or partially fall outside the wavelength range of the library.
        '''
        # Comparing scalar Quantities in a per-template/per-band loop costs ~10 us
        # each once unit conversion is included, which for a 10k-template library is
        # tens of seconds per fitted object. Strip the units once and broadcast.
        cache = self.__dict__.setdefault('_mask_band_cache', {})
        key = (tuple(bands), library, bool(zero_below_min_wav))
        cached = cache.get(key)
        if cached is not None:
            return cached

        ranges = self.template_ranges[library]
        unit = ranges.unit
        max_wav = ranges[:, 1].to_value(unit)
        if zero_below_min_wav:
            min_wav = np.zeros_like(max_wav)
        else:
            min_wav = ranges[:, 0].to_value(unit)

        band_wavs = np.array([self.filter_wavs[band].to_value(unit) for band in bands])

        grid = (band_wavs[None, :] >= min_wav[:, None]) & (
            band_wavs[None, :] <= max_wav[:, None]
        )

        cache[key] = grid
        return grid

    def fit_catalog(self,
                photometry_function: Callable = None,
                bands: List[str] = 'internal',
                photometry_function_kwargs: dict = {},
                libraries_to_fit: Union[str, List[str]] = 'all',
                sys_err=None,
                filter_mask=None,
                subset=None,
                fnu=None,
                efnu=None,
                catalogue_ids=None,
                dump_fit_results=False,
                dump_fit_results_path='fit_results.pkl',
                flux_below_template_range_behaviour='zero',
                zp=None,
                min_pc_err=0.0,
                min_pc_err_mode='floor',
                template_err=None,
                require_full_coverage=False,
                allow_negative=False):
        '''
        Photometry function should be a function that returns the fluxes and flux errors to be fit. Or directly provide the fluxes and errors.

        Error model. The fitted data are fnu*zp and the variance of band i is

            sigma_i^2 = zp_i^2 * (efnu_i'^2 + (sys_err*max(fnu_i, 0))^2 + (tef_i*max(fnu_i, 0))^2)

        where efnu' is efnu after the optional min_pc_err floor. This is the error model of eazy-py
        (SYS_ERR via set_sys_err(positive=True), the template error function TEF, and the zero-points
        ez.zp). All terms default to off, which gives the behaviour of earlier versions, except that
        sys_err now applies to positive fluxes only, as in EAZY (it used to apply to |fnu|).

        Parameters
        ----------
        photometry_function : Callable
            Function that returns the fluxes and flux errors to be fit.
        bands : List[str]
            List of bands to fit. All per-band arrays below (zp, template_err) follow this order.
        photometry_function_kwargs : dict, optional
            Keyword arguments for the photometry function. The default is {}.
        libraries_to_fit : Union[str, List[str]], optional
            Libraries to fit. The default is 'all'.
        sys_err : float, optional
            Fractional systematic error added in quadrature, sys_err*max(fnu, 0), as EAZY's SYS_ERR.
            Negative fluxes get no systematic term. The default is None (no systematic error).
        filter_mask : np.ndarray, optional
            Not used (the per-template band mask is built from the library wavelength ranges).
        subset : array, optional
            Boolean or index array selecting the OBJECTS (rows) to fit. Results for a subset are
            returned but not stored on the instance. The default is None (all objects).
        fnu : np.ndarray, optional
            Fluxes to fit if not using photometry_function. The default is None.
        efnu : np.ndarray, optional
            Errors to fit if not using photometry_function. The default is None.
        catalogue_ids : List, optional
            List of catalogue ids. The default is None.
        dump_fit_results : bool, optional
            Whether to dump the fit results to a pickle file. The default is False.
        dump_fit_results_path : str, optional
            Path to dump the fit results. The default is 'fit_results.pkl'.
        flux_below_template_range_behaviour : str, optional
            Behaviour for fluxes in bands which fall below the minimum wavelength of the library for
            that template. Options are 'clip' (don't fit bands below the minimum wavelength),
            or 'zero' (assume template flux below the minimum wavelength is zero, which can help
            constrain fits for very low temperature templates). The default is 'zero'.
        zp : array, optional
            Multiplicative zero-point per band (EAZY's ez.zp), shape (NBAND,) or (NOBJ, NBAND), aligned
            with ``bands``. Flux and error are both multiplied by it inside the fit, so passing zp is
            equivalent to pre-multiplying fnu and efnu. The default is None (all ones).
        min_pc_err : float, optional
            Fractional error floor applied to efnu for positive fluxes with positive errors, before
            sys_err and template_err. The default is 0 (off).
        min_pc_err_mode : str, optional
            'floor': efnu = max(efnu, min_pc_err*fnu), as EazyRunner(fit_min_pc_error=...) does by
            default. 'quadrature': efnu = sqrt(efnu^2 + (min_pc_err*fnu)^2), as EazyRunner does with
            add_min_flux_error_in_quadrature=True. The default is 'floor'.
        template_err : array or callable, optional
            Fractional template error added in quadrature as template_err*max(fnu, 0), like EAZY's TEF.
            Either an array of shape (NBAND,) (the same for all templates), an array of shape
            (NSTAR, NBAND), or a callable f(template_index) -> (NBAND,) array, where template_index is
            the index into the combined grid of ``libraries_to_fit`` (use get_template_parameters(i)
            to map it to a spectral type). Band order follows ``bands``. The default is None.
        require_full_coverage : bool, optional
            If True, a template whose wavelength range does not cover every band in which an object
            has data gets chi2 = NaN (and tnorm = NaN) for that object, instead of being fitted on
            the covered bands only. The default is False.
        allow_negative : bool, optional
            If False (the default), template normalisations are constrained to be >= 0: a template
            whose unconstrained fit is negative gets tnorm = 0 and the chi2 of a zero model. True
            gives the unconstrained least-squares fit (the behaviour before 2026-12-02).

        Returns
        -------
        dict, also set as attributes when subset is None:
            star_tnorm, star_chi2 (NOBJ, NSTAR); star_min_ix, star_min_chi2, star_min_chinu (NOBJ), as before;
            star_min_m2lnl : -2 ln L of the best template, chi2 + sum_i ln(2 pi sigma_i^2) over the bands
                it used (sigma in nJy, zp-scaled); compares fits with different error models.
            star_min_logdet : the sum_i ln(2 pi sigma_i^2) term alone.
            star_min_nband : number of bands in the best template's chi2.
            star_min_partial : True where the best template's chi2 used fewer bands than nusefilt
                (bands with data outside its wavelength range were dropped).
            star_min_weights, star_min_bandmask : (NOBJ, NFILT) weights 1/sigma^2 and band mask of the
                best template, in self.bands_to_fit order.
        '''

        assert photometry_function is not None or (fnu is not None and efnu is not None), 'Provide either a photometry function or fluxes and errors.'

        if bands == 'internal':
            bands = self.model_filters
        # Work on a copy: unrecognised bands are removed below, which used to edit the caller's list
        # (and self.model_filters when bands='internal').
        bands = list(bands)
        assert min_pc_err_mode in ('floor', 'quadrature'), "min_pc_err_mode must be 'floor' or 'quadrature'."


        if photometry_function is not None:
            fnu, efnu = photometry_function(**photometry_function_kwargs)

        # Helps with fitting one object catalogues
        fnu = np.atleast_2d(fnu)
        efnu = np.atleast_2d(efnu)

        assert len(fnu) == len(efnu), 'Flux and error arrays must be the same length.'
        assert len(fnu[0]) == len(bands), f'Flux and error arrays must have the same number of bands, got {len(fnu[0])} and {len(bands)}.'
        assert type(fnu) is u.Quantity, 'Fluxes must be astropy Quantities.'
        assert type(efnu) is u.Quantity, 'Errors must be astropy Quantities.'

        self.catalogue_ids = catalogue_ids
        if subset is None:
            self.eazy_comparison = None  # set again by fit_like_eazy after this call
        if catalogue_ids is not None:
            assert len(catalogue_ids) == len(fnu), 'Catalogue IDs must be the same length as the fluxes.'

        self.fnu = fnu.to(u.nJy).value
        self.efnu = efnu.to(u.nJy).value


        # Get template grid here.
        if libraries_to_fit == 'all':
            libraries_to_fit = self.libraries

        # Make mask for columns in self.model_filters that aren't in bands

        split_model_filters = [i.split('.')[-1] for i in self.model_filters]

        fitted_bands = []
        phot_bands = []
        # input column of each entry of phot_bands (columns of unrecognised bands are skipped,
        # so phot_bands positions are not input column positions once a band is removed)
        phot_cols = []
        band_idx = []
        band_compar_dict = {}
        to_remove = []
        n_input_bands = len(bands)
        for col, band in enumerate(bands):
            if band not in self.model_filters:
                # check all filters in split_model_filters are unique
                #if len(split_model_filters) != len(set(split_model_filters)):
                #    duplicates = [item for item, count in collections.Counter(split_model_filters).items() if count > 1]
                #    raise Exception(f'Didn\'t recognize {band} and the attempt to compare to filters without instrument names resulted in duplicate {duplicates}. Please provide the full filter name. E.g. ACS_WFC.F814W')
                if band in split_model_filters:
                    # Check if band is in split_model_filters more than once
                    if split_model_filters.count(band) > 1:
                        raise Exception(f'Band {band} is in internal filter dictionary more than once. Please provide the full filter name. E.g. ACS_WFC.F814W')
                    match_idx = split_model_filters.index(band)
                    full_band = self.model_filters[match_idx]
                    if self.verbose:
                        print(f'Warning! Assuming {band} is the same as {full_band}')
                    self.filter_wavs[band] = self.filter_wavs[full_band]
                    self.filter_ranges[band] = self.filter_ranges[full_band]
                    self.filter_instruments[band] = self.filter_instruments[full_band]
                    band_compar_dict[band] = full_band
                    phot_bands.append(full_band)
                    phot_cols.append(col)
                    fitted_bands.append(full_band)
                    band_idx.append(match_idx)
                else:
                    
                    print(f'Warning! Band {band} not in model_filters. Removing from bands to fit.')
                    to_remove.append(band)
            else:
                phot_bands.append(band)
                phot_cols.append(col)
                fitted_bands.append(band)
                band_compar_dict[band] = band
                #print(f'Found {band}')
                band_idx.append(self.model_filters.index(band))

        if len(to_remove) > 0:
            if self.verbose:
                print(f'Removing {to_remove} from bands to fit.')
            for band in to_remove:
                bands.remove(band)
        '''
        min_wav, max_wav = self.wavelength_range_of_bands(fitted_bands)
        check_band_ranges = False

        extreme_min_wav, extreme_max_wav = 0 * u.um, np.inf * u.um
        for library in libraries_to_fit:
            library_min_wav, library_max_wav = self.wavelength_range_of_library(library)
            library_extreme_min_wav, library_extreme_max_wav = self.extreme_wavelength_range_of_library(library)

            print(f'Library {library} wavelength range: {library_min_wav.to(u.um)} - {library_max_wav.to(u.um)}')
            if library_min_wav > min_wav:
                print(f'Warning! Minimum wavelength of library {library} is greater than minimum wavelength of bands to fit. {library_min_wav.to(u.um):.2f} > {min_wav.to(u.um):.2f}')
                if min_wav > library_extreme_min_wav:
                    print(f'You can extend this range to {library_extreme_min_wav.to(u.um)} to include the minimum wavelength of the library {library} by recompting the photometry grid.') 
                check_band_ranges = True

            if library_max_wav < max_wav:
                print(f'Warning! Maximum wavelength of library {library} is less than maximum wavelength of bands to fit. {library_max_wav.to(u.um):.2f} < {max_wav.to(u.um):.2f}')
                if max_wav < library_extreme_max_wav:
                    print(f'You can extend this range to {library_extreme_max_wav.to(u.um):.2f} to include the maximum wavelength of the library {library} by recompting the photometry grid.')
                check_band_ranges = True

            extreme_min_wav = max(extreme_min_wav, library_extreme_min_wav)
            extreme_max_wav = min(extreme_max_wav, library_extreme_max_wav)

        if check_band_ranges:
            if outside_wav_range_behaviour == 'clip':
                print('Clipping bands to fit to the wavelength range of the library.')
                fitted_bands = [band for band in fitted_bands if self.filter_wavs[band] >= extreme_min_wav and self.filter_wavs[band] <= extreme_max_wav]

            elif outside_wav_range_behaviour == 'subset':
                print('Subsetting templates to fit to the wavelength range of the bands.')
                libraries_to_fit = [library for library in libraries_to_fit if self.wavelength_range_of_library(library)[0] < min_wav and self.wavelength_range_of_library(library)[1] > max_wav]

                if len(libraries_to_fit) == 0:
                    raise Exception('No libraries to fit. Please provide bands that are within the wavelength range of the library or change the value of outside_wav_range_behaviour.')
            else:
                raise Exception('Unknown value for outside_wav_range_behaviour. Please provide either "clip" or "subset".')
        '''

        grid = self._build_combined_template_grid(libraries_to_fit)

        if self.verbose:
            print(f'Fitting with {", ".join(libraries_to_fit)} libraries with {np.shape(grid)[1]} templates.')

        mask = np.array([i in fitted_bands for i in self.model_filters])
        # Check actual bands are in the same order as self.model_filters
        self.bands_to_fit = fitted_bands
        self.bands_to_fit = [
            band for band in self.model_filters if band in fitted_bands
        ]
        self.mask = mask
        self.reduced_template_grid = grid[self.mask, :].T

        idxs = np.array([i for i, band in enumerate(phot_bands) if band in self.bands_to_fit])

        phot_to_model_order = np.array(
            [phot_bands.index(band) for band in self.bands_to_fit]
        )
        # Input column of each fitted band (identical to phot_to_model_order unless a band was removed).
        idxs = np.array([phot_cols[j] for j in phot_to_model_order])
        self.fit_input_columns = idxs

        total_filter_mask = np.ones_like(self.reduced_template_grid, dtype=bool)
        for library in libraries_to_fit:
            filter_mask = self._catalogue_mask_bands(self.bands_to_fit, library, zero_below_min_wav=(flux_below_template_range_behaviour=='zero'))
            total_filter_mask[self.idx_ranges[library][0]:self.idx_ranges[library][1], :] = filter_mask

        self.total_filter_mask = total_filter_mask

        if self.verbose:
            print(f'Fitting {len(fitted_bands)} bands: {fitted_bands}')

        # Generate ok_data to mask nan fluxes and nan errors

        self.NFILT = len(fitted_bands)
        self.fnu = self.fnu[:, idxs]
        self.efnu = self.efnu[:, idxs]
        ok_data = np.isfinite(self.fnu) & np.isfinite(self.efnu) & (self.efnu > 0)
        if zp is None:
            self.zp = np.ones_like(self.fnu)
        else:
            zp_arr = np.atleast_2d(np.asarray(zp, dtype=float))
            assert zp_arr.shape[-1] == n_input_bands, f'zp must have one entry per band ({n_input_bands}), got {zp_arr.shape[-1]}.'
            assert np.all(np.isfinite(zp_arr)) and np.all(zp_arr > 0), 'zp must be finite and positive.'
            self.zp = np.broadcast_to(zp_arr[:, idxs], self.fnu.shape).astype(float).copy()
        if min_pc_err and min_pc_err > 0:
            # Same definition as EazyRunner.collect_photometry: positive fluxes with positive errors only.
            with np.errstate(invalid='ignore'):
                floor_ok = ok_data & (self.fnu > 0)
            if min_pc_err_mode == 'floor':
                self.efnu[floor_ok] = np.maximum(self.efnu[floor_ok], min_pc_err * self.fnu[floor_ok])
            else:
                self.efnu[floor_ok] = np.sqrt(self.efnu[floor_ok]**2 + (min_pc_err * self.fnu[floor_ok])**2)
        self.ok_data = ok_data
        self.nusefilt = self.ok_data.sum(axis=1)

        assert len(self.bands_to_fit) == self.NFILT, f'Number of bands to fit does not match number of bands in fluxes: {len(self.bands_to_fit)} != {self.NFILT}'

        tef = None
        if template_err is not None:
            nstar = self.reduced_template_grid.shape[0]
            if callable(template_err):
                tef = np.array([np.asarray(template_err(i), dtype=float) for i in range(nstar)])
            else:
                tef = np.asarray(template_err, dtype=float)
            assert tef.shape[-1] == n_input_bands, f'template_err must have one entry per band ({n_input_bands}), got shape {tef.shape}.'
            assert tef.ndim == 1 or tef.shape == (nstar, n_input_bands), f'template_err must be (NBAND,) or (NSTAR, NBAND) = ({nstar}, {n_input_bands}), got {tef.shape}.'
            assert np.all(np.isfinite(tef)) and np.all(tef >= 0), 'template_err must be finite and >= 0.'
            tef = tef[..., idxs]
        self.template_err = tef

        fit_results = self._fit_lsq_mask(self.reduced_template_grid, filter_mask=total_filter_mask, subset=subset, sys_err=sys_err,
                                         template_err=tef, require_full_coverage=require_full_coverage,
                                         allow_negative=allow_negative)

        if dump_fit_results:
            keys_to_dump = ['fnu', 'efnu', 'zp', 'ok_data', 'nusefilt', 'bands_to_fit', 'catalogue_ids', 'mask']
            dump_dict = {key: getattr(self, key) for key in keys_to_dump}
            dump_dict.update(fit_results)

            if '/' in dump_fit_results_path:
                path = dump_fit_results_path.split('/')
                path = '/'.join(path[:-1])
                if not os.path.exists(path):
                    os.makedirs(path)

            if not dump_fit_results_path.endswith('.pkl'):
                dump_fit_results_path = f'{dump_fit_results_path}.pkl'

            with open(dump_fit_results_path, 'wb') as f:
                import pickle
                pickle.dump(dump_dict, f, protocol=5) # Efficient binary protocol for large files

        return fit_results

    def fit_like_eazy(self, ez, band_map, idx=None, mw='eazy', template_err=None,
                      require_full_coverage=False, check_efnu=True, **fit_kwargs):
        '''Fit the dwarf templates to exactly the data and error model an eazy-py PhotoZ object fitted,
        and cross-evaluate the dwarf and galaxy models under both sets of weights.

        Data. EAZY fits fnu*ext_redden*zp with errors efnu*ext_redden*zp, where efnu already holds
        SYS_ERR*max(fnu, 0) in quadrature (set_sys_err at load), against a template grid reddened by
        MW_EBV. This method passes fnu*ext_redden and efnu_orig*ext_redden to fit_catalog with
        zp = ez.zp and sys_err = SYS_ERR, so SYS_ERR enters once and only for positive fluxes (eazy's own
        fit_phoenix_stars adds it a second time). The same objects (all rows, or ``idx``) and bands
        (ez.f_numbers, mapped to BDFit band names by ``band_map``) and ez.ok_data are used. Fluxes are
        converted from the catalogue unit (PRIOR_ABZP) to nJy.

        Milky Way extinction. ``mw='eazy'`` (default): the dwarfs see the data in the system EAZY's chi2
        used, fnu*ext_redden, i.e. the catalogue as observed if CAT_HAS_EXTCORR is false, re-reddened by
        MW_EBV if it is true; the dwarf templates are not reddened (dwarfs in front of the dust, as eazy's
        fit_phoenix_stars default apply_extcorr=False). ``mw='behind_dust'``: the dwarf templates are
        reddened by the full MW_EBV column (ez.ext_corr), implemented by dividing data and errors by
        ext_corr, which gives the same chi2. With MW_EBV = 0 (EazyRunner, which de-reddens the catalogue
        per object before EAZY) ext_corr = ext_redden = 1 and the two are identical: the dwarfs then see the
        de-reddened catalogue, exactly as EAZY does.

        Parameters
        ----------
        ez : eazy.photoz.PhotoZ
            After PhotoZ initialisation; for the cross-evaluations also after ez.fit_catalog (or
            fit_at_zbest), which sets zbest and fmodel. Without them the galaxy columns are NaN.
        band_map : dict
            EAZY filter number (int, or 'F<n>') -> BDFit band name (e.g. 'NISP.H'). Every ez.f_numbers entry
            must be mapped to a band BDFit knows.
        idx : array, optional
            Boolean or index array of the ez rows to fit. The default is all rows.
        mw : str
            'eazy' or 'behind_dust', see above.
        template_err : array or callable, optional
            Dwarf template error, as in fit_catalog (band order = ez.f_numbers order). EAZY's TEF is not
            applied to the dwarfs; it is used only for the EAZY-weight cross-evaluations.
        require_full_coverage : bool
            As in fit_catalog.
        check_efnu : bool
            Warn if ez.efnu differs from sqrt(efnu_orig^2 + (SYS_ERR*max(fnu, 0))^2) (e.g. after
            ez.error_residuals()); the dwarf fit then does not see the errors EAZY fitted with.
        **fit_kwargs
            Passed to fit_catalog (libraries_to_fit, flux_below_template_range_behaviour, min_pc_err, ...).
            Do not pass min_pc_err for EAZY catalogues that already carry the floor (EazyRunner applies it
            to the catalogue before EAZY sees it).

        Returns
        -------
        dict with the fit_catalog results plus, per object (all chi2 and -2 ln L evaluated in the EAZY
        system, nJy, over the bands of the best dwarf template's chi2: ez.ok_data and inside its wavelength
        range; -2 ln L = chi2 + sum ln(2 pi sigma^2) over those bands):
            bd_chi2, bd_m2lnl                     best dwarf model, dwarf weights (= star_min_chi2 / m2lnl)
            gal_chi2_bdweights, gal_m2lnl_bdweights  EAZY best-fit model (ez.fmodel), dwarf weights
                                                  (analogue of eazy's star_gal_chi2 without the double SYS_ERR)
            bd_chi2_eazyweights, bd_m2lnl_eazyweights  best dwarf model (its own normalisation), EAZY weights:
                                                  ez.efnu*ext_redden*zp plus TEF(zbest)*max(data, 0) in quadrature
            gal_chi2_eazyweights, gal_m2lnl_eazyweights  EAZY model, EAZY weights (equals ez.chi2_best when
                                                  the dwarf template covers every band)
            ez_chi2_best                          ez.chi2_best as stored
            nband, partial                        bands in the comparison; best dwarf template dropped bands
            gal_ok                                EAZY fitted the object (zbest inside the z grid)
        and metadata: bands (BDFit names, fitted order), f_numbers (same order), columns (index into ez
        filters), rows, mw, to_njy. Also stored as self.eazy_comparison.
        '''
        f_numbers = [int(f) for f in np.atleast_1d(ez.f_numbers)]
        bands, missing = [], []
        for f in f_numbers:
            band = band_map.get(f, band_map.get(f'F{f}', band_map.get(str(f))))
            if band is None:
                missing.append(f)
            bands.append(band)
        if missing:
            raise KeyError(f'band_map has no BDFit band for EAZY filters {missing}.')

        nobj = ez.fnu.shape[0]
        rows = np.arange(nobj) if idx is None else np.arange(nobj)[np.asarray(idx)]
        to_njy = 10 ** (-0.4 * (float(ez.param['PRIOR_ABZP']) - 31.4))
        zp = np.asarray(ez.zp, dtype=float)
        ext_redden = np.asarray(ez.ext_redden, dtype=float)
        ext_corr = np.asarray(ez.ext_corr, dtype=float)
        sys_err = float(ez.param['SYS_ERR'] or 0.0)
        if mw not in ('eazy', 'behind_dust'):
            raise ValueError("mw must be 'eazy' or 'behind_dust'.")

        ok = np.asarray(ez.ok_data[rows], dtype=bool)
        fnu_raw = np.asarray(ez.fnu[rows], dtype=float)
        efnu_orig = np.asarray(ez.efnu_orig[rows], dtype=float)

        if check_efnu:
            recon = np.sqrt(efnu_orig**2 + (sys_err * np.maximum(fnu_raw, 0.))**2)
            ez_efnu = np.asarray(ez.efnu[rows], dtype=float)
            with np.errstate(divide='ignore', invalid='ignore'):
                rel = np.abs(recon - ez_efnu) / ez_efnu
            if np.any(ok & (rel > 1e-4)):
                warnings.warn('ez.efnu differs from efnu_orig + SYS_ERR (e.g. after error_residuals); the dwarf '
                              'fit uses efnu_orig + SYS_ERR, the EAZY-weight columns use ez.efnu.')

        # Data in the system EAZY's chi2 used, before zp (zp is passed to fit_catalog).
        fnu = fnu_raw * ext_redden
        efnu = efnu_orig * ext_redden
        if mw == 'behind_dust':
            fnu = fnu / ext_corr
            efnu = efnu / ext_corr
        fnu[~ok] = np.nan
        efnu[~ok] = np.nan

        ids = None
        if getattr(ez, 'OBJID', None) is not None:
            ids = np.asarray(ez.OBJID)[rows]
        ids = fit_kwargs.pop('catalogue_ids', ids)

        fit_results = self.fit_catalog(fnu=fnu * to_njy * u.nJy, efnu=efnu * to_njy * u.nJy, bands=bands,
                                       zp=zp, sys_err=sys_err, template_err=template_err,
                                       require_full_coverage=require_full_coverage, catalogue_ids=ids,
                                       **fit_kwargs)
        if len(self.bands_to_fit) != len(f_numbers):
            raise ValueError(f'Only {len(self.bands_to_fit)} of the {len(f_numbers)} EAZY bands could be fitted '
                             f'({self.bands_to_fit}); check band_map against StarFit.model_filters.')

        cols = np.asarray(self.fit_input_columns)
        best = self.star_min_ix
        valid = best >= 0
        mask = self.star_min_bandmask                       # (N, NFILT) bands of the best dwarf chi2
        scale = (ext_corr[cols] if mw == 'behind_dust' else np.ones(len(cols)))[None, :]

        # EAZY-system data and the two models, in nJy and fitted-band order.
        data = (fnu_raw * ext_redden * zp)[:, cols] * to_njy
        grid = self.reduced_template_grid                    # (NSTAR, NFILT)
        tn = np.where(valid, self.star_tnorm[np.arange(len(rows)), np.where(valid, best, 0)], np.nan)
        m_bd = tn[:, None].astype(float) * grid[np.where(valid, best, 0)] * scale
        with np.errstate(divide='ignore', invalid='ignore'):
            var_bd = np.where(mask, 1.0 / self.star_min_weights, np.nan) * scale**2

        zbest = getattr(ez, 'zbest', None)
        fmodel = getattr(ez, 'fmodel', None)
        if zbest is not None and fmodel is not None:
            zb = np.asarray(zbest, dtype=float)[rows]
            gal_ok = (zb > ez.zgrid[0]) & (zb < ez.zgrid[-1])
            m_gal = np.asarray(fmodel, dtype=float)[rows][:, cols] * to_njy
            fcorr = fnu_raw * ext_redden * zp
            tef = np.asarray(ez.TEF(np.where(gal_ok, zb, ez.zgrid[1])[:, None]), dtype=float)
            var_ez = ((np.asarray(ez.efnu[rows], dtype=float) * ext_redden * zp)**2
                      + (tef * np.maximum(fcorr, 0.))**2)[:, cols] * to_njy**2
            ez_chi2_best = np.asarray(ez.chi2_best, dtype=float)[rows]
        else:
            warnings.warn('ez has no zbest/fmodel (run ez.fit_catalog first); galaxy columns are NaN.')
            gal_ok = np.zeros(len(rows), dtype=bool)
            m_gal = np.full(data.shape, np.nan)
            var_ez = np.full(data.shape, np.nan)
            ez_chi2_best = np.full(len(rows), np.nan)

        def _chi2_m2lnl(model, var, rows_ok):
            with np.errstate(divide='ignore', invalid='ignore'):
                chi2 = np.where(mask, (data - model)**2 / var, 0.0).sum(axis=1)
                logdet = np.where(mask, np.log(2 * np.pi * var), 0.0).sum(axis=1)
            chi2 = np.where(rows_ok, chi2, np.nan)
            return chi2, np.where(rows_ok, chi2 + logdet, np.nan)

        bd_chi2, bd_m2lnl = _chi2_m2lnl(m_bd, var_bd, valid)
        gal_chi2_bdw, gal_m2lnl_bdw = _chi2_m2lnl(m_gal, var_bd, valid & gal_ok)
        bd_chi2_ezw, bd_m2lnl_ezw = _chi2_m2lnl(m_bd, var_ez, valid & gal_ok)
        gal_chi2_ezw, gal_m2lnl_ezw = _chi2_m2lnl(m_gal, var_ez, valid & gal_ok)

        out = dict(fit_results)
        out.update(
            bd_chi2=bd_chi2, bd_m2lnl=bd_m2lnl,
            gal_chi2_bdweights=gal_chi2_bdw, gal_m2lnl_bdweights=gal_m2lnl_bdw,
            bd_chi2_eazyweights=bd_chi2_ezw, bd_m2lnl_eazyweights=bd_m2lnl_ezw,
            gal_chi2_eazyweights=gal_chi2_ezw, gal_m2lnl_eazyweights=gal_m2lnl_ezw,
            ez_chi2_best=ez_chi2_best, nband=self.star_min_nband, partial=self.star_min_partial,
            gal_ok=gal_ok, bands=list(self.bands_to_fit), f_numbers=[f_numbers[c] for c in cols],
            columns=cols, rows=rows, mw=mw, to_njy=to_njy,
        )
        self.eazy_comparison = out
        return out

    def empirical_ucd_summary(self, library=DEFAULT_EMPIRICAL_LIBRARY, distance_prior='none', d_max_pc=None,
                              delta_chi2=1.0):
        '''Optional per-object summary over the templates of one empirical UCD library
        (run fit_catalog first; the library must be part of the fit).

        For object i and template j the fit gives chi2_ij (profiled over the normalisation)
        and a distance d_ij = R_ref / sqrt(norm_ij * scale). Template weights are
        w_ij = exp(-(chi2_ij - min_j chi2_ij) / 2) * p(d_ij), with p(d) = 1 ('none') or
        p(d) proportional to d^2 ('volume', uniform space density), and p = 0 beyond d_max_pc.

        Returns an astropy Table with, per object:
          best_template, best_spt, best_spt_str, best_met, best_chi2, best_distance_pc,
          best_abs_mag_H     -- the minimum-chi2 template;
          spt_lo, spt_hi     -- range of SpT among templates with chi2 <= min + delta_chi2;
          spt_mean, spt_std  -- weighted mean / std of SpT;
          distance_pc_med    -- weighted median distance;
          chi2_marg          -- -2 ln[ sum_j w'_ij exp(-chi2_ij / 2) ], w' the prior weights
                                normalised to sum to 1 over templates with finite chi2 (a
                                template-marginalised chi2, profile likelihood in the scale);
          n_templates        -- templates with a finite chi2.
        Existing outputs (star_min_ix etc.) are not changed.
        '''
        assert hasattr(self, 'star_chi2'), 'Fit the catalogue first.'
        assert library in self.idx_ranges, f'{library} was not part of the fit.'
        lo, hi = self.idx_ranges[library]
        chi2 = np.asarray(self.star_chi2[:, lo:hi], dtype=float)
        norm = np.asarray(self.star_tnorm[:, lo:hi], dtype=float)
        params = self.template_parameters[library]
        spt = np.asarray(params['spt'], dtype=float)
        absH = np.asarray(params.get('abs_mag_H', np.full(len(spt), np.nan)), dtype=float)
        met = np.asarray([str(i) for i in params.get('met', [''] * len(spt))])
        names = np.asarray(self.template_names[library])
        r_ref_cm = (self.template_r_ref.get(library) or EMPIRICAL_R_REF_RSUN) * u.Rsun.to(u.cm)
        with np.errstate(divide='ignore', invalid='ignore'):
            d_pc = r_ref_cm / np.sqrt(norm * self.scaling_factors[library]) / u.pc.to(u.cm)
        good = np.isfinite(chi2) & np.isfinite(d_pc) & (norm > 0)
        chi2 = np.where(good, chi2, np.inf)
        if distance_prior == 'none':
            prior = np.where(good, 1.0, 0.0)
        elif distance_prior == 'volume':
            prior = np.where(good, d_pc ** 2, 0.0)
        else:
            raise ValueError("distance_prior must be 'none' or 'volume'")
        if d_max_pc is not None:
            prior = np.where(d_pc <= d_max_pc, prior, 0.0)
        psum = prior.sum(axis=1, keepdims=True)
        prior_n = np.where(psum > 0, prior / np.where(psum > 0, psum, 1.0), 0.0)
        cmin = np.min(chi2, axis=1)
        ok = np.isfinite(cmin)
        rel = np.exp(-0.5 * (chi2 - np.where(ok, cmin, 0.0)[:, None]))
        w = rel * prior_n
        wsum = w.sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            chi2_marg = np.where(ok & (wsum > 0), cmin - 2 * np.log(wsum), np.nan)
            wn = w / np.where(wsum > 0, wsum, np.nan)[:, None]
            spt_mean = np.nansum(wn * spt[None, :], axis=1)
            spt_std = np.sqrt(np.nansum(wn * (spt[None, :] - spt_mean[:, None]) ** 2, axis=1))
        best = np.argmin(chi2, axis=1)
        rows = np.arange(len(best))
        within = chi2 <= (cmin + delta_chi2)[:, None]
        spt_lo = np.where(ok, np.min(np.where(within, spt[None, :], np.inf), axis=1), np.nan)
        spt_hi = np.where(ok, np.max(np.where(within, spt[None, :], -np.inf), axis=1), np.nan)
        d_med = np.full(len(best), np.nan)
        for i in np.where(ok & (wsum > 0))[0]:
            o = np.argsort(d_pc[i])
            c = np.cumsum(np.nan_to_num(wn[i, o]))
            d_med[i] = d_pc[i, o][np.searchsorted(c, 0.5)]
        out = Table()
        if getattr(self, 'catalogue_ids', None) is not None:
            out['id'] = self.catalogue_ids
        out['best_template'] = np.where(ok, names[best], '')
        out['best_spt'] = np.where(ok, spt[best], np.nan)
        out['best_spt_str'] = [self._type_from_spt(i) for i in out['best_spt']]
        out['best_met'] = np.where(ok, met[best], '')
        out['best_chi2'] = np.where(ok, cmin, np.nan)
        out['best_distance_pc'] = np.where(ok, d_pc[rows, best], np.nan)
        out['best_abs_mag_H'] = np.where(ok, absH[best], np.nan)
        out['spt_lo'] = spt_lo
        out['spt_hi'] = spt_hi
        out['spt_mean'] = np.where(ok, spt_mean, np.nan)
        out['spt_std'] = np.where(ok, spt_std, np.nan)
        out['distance_pc_med'] = d_med
        out['chi2_marg'] = chi2_marg
        out['n_templates'] = good.sum(axis=1)
        out.meta['library'] = library
        out.meta['distance_prior'] = distance_prior
        out.meta['d_max_pc'] = d_max_pc
        return out

    def get_catalog_physical_params(self):
        assert hasattr(self, 'star_tnorm'), 'Fit the catalogue first.'
        assert hasattr(self, 'star_min_ix'), 'Fit the catalogue first.'

        distances = np.zeros(len(self.star_min_ix))
        masses = np.zeros(len(self.star_min_ix))
        radii = np.zeros(len(self.star_min_ix))

        for i in range(len(self.star_min_ix)):
            norm = self.star_tnorm[i, self.star_min_ix[i]]
            results = self.get_physical_params(self.star_min_ix[i], norm)
            if results is not None:
                distance = results['distance']
                mass = results['mass']
                radius = results['radius']

            if mass is not None:
                masses[i] = mass.to(u.M_sun).value
            if radius is not None:
                radii[i] = radius.to(u.R_sun).value
            if distance is not None:
                distances[i] = distance.to(u.pc).value

        distances = distances * u.pc
        masses = masses * u.M_sun
        radii = radii * u.R_sun

        return distances, masses, radii

    def load_results_from_pickle(self, path):
        import pickle
        with open(path, 'rb') as f:
            results = pickle.load(f)

        for key in results.keys():
            if key == 'mask':
                self.reduce_template_grid = self.combined_template_grid[results[key], :].T

            setattr(self, key, results[key])

    def plot_fit(self, idx=None, cat_id=None, wav_unit=u.micron, flux_unit=u.nJy, override_template_ix=None, test_scale=1):

        assert idx is not None or cat_id is not None, 'Provide either an index or a catalogue id. (if catalogue IDs were provided during fitting'

        if cat_id is not None and idx is not None:
            raise Exception('Provide either an index or a catalogue id, not both.')

        if cat_id is not None:
            idx = np.where(self.catalogue_ids == cat_id)[0][0]
            pname = f'id: {cat_id} (idx: {idx})'
        else:
            pname = f'idx: {idx}'
            if self.catalogue_ids is not None:
                pname = f'{pname} (id: {self.catalogue_ids[idx]})'

        wavs = np.array([self.filter_wavs[band].to(wav_unit).value for band in self.bands_to_fit])
        flux = self.fnu[idx] * u.nJy
        flux_err = self.efnu[idx] * u.nJy

        # Make SED plot and normalized residual plot
        fig, ax = plt.subplots(2, 1, figsize=(6, 4), sharex=True, gridspec_kw={'height_ratios': [3, 1]}, dpi=200)

        if flux_unit != u.ABmag:
            err = flux_err.to(flux_unit, equivalencies=u.spectral_density(wavs*wav_unit)).value
        else:
            flux = flux.to(u.Jy)
            flux_err = flux_err.to(u.Jy)

            err_low = np.abs(2.5*np.log10(1 - flux_err/flux))
            err_high = np.abs(2.5*np.log10(1 + flux_err/flux))
            err = np.array([err_high, err_low])
            ax[0].invert_yaxis()

        plot_flux = flux.to(flux_unit, equivalencies=u.spectral_density(wavs*wav_unit)).value

        ax[0].errorbar(wavs, plot_flux, yerr=err, fmt='o', label='Phot.',
                        color='crimson', markeredgecolor='k', zorder=10)

        ax[0].set_xlim(ax[0].get_xlim())

        if flux_unit == u.ABmag:

            # plot any negative fluxes as 3 sigma upper limits
            for i, f in enumerate(flux):
                if f < 0:
                    from matplotlib.patches import FancyArrowPatch
                    error_3sigma = 3*flux_err[i]
                    error_3sigma = error_3sigma.to(flux_unit, equivalencies=u.spectral_density(wavs[i]*wav_unit)).value
                    length = abs(ax[0].get_ylim()[1] - ax[0].get_ylim()[0])*0.15
                    ax[0].add_patch(FancyArrowPatch((wavs[i], error_3sigma), (wavs[i], error_3sigma+length), facecolor='crimson', zorder=10, edgecolor='k', arrowstyle='-|>, scaleA=3', mutation_scale=8))

        if override_template_ix is not None:
            best_ix = override_template_ix
        else:
            best_ix = self.star_min_ix[idx]

        if best_ix != -1:
            model_phot = self.star_tnorm[idx, best_ix] * self.reduced_template_grid[best_ix] * u.nJy
            unmasked_bands = self.total_filter_mask[best_ix, :]
            plot_model_phot = model_phot.to(flux_unit, equivalencies=u.spectral_density(wavs*wav_unit)).value

            ax[0].scatter(wavs[unmasked_bands], plot_model_phot[unmasked_bands], label='Best Fit Phot.', facecolor='navy', edgecolor='white', zorder=10)
            ax[1].scatter(wavs[unmasked_bands], ((flux - model_phot) / flux_err)[unmasked_bands], facecolor='navy', edgecolor='white', zorder=10)

            ax[0].scatter(wavs[~unmasked_bands], plot_model_phot[~unmasked_bands], label='Masked Phot.', facecolor='navy', edgecolor='red', zorder=10, alpha=0.5)

            library, name = self.get_template_name(best_ix)

            self.plot_best_template(best_ix, idx, ax=ax[0], color='navy', wav_unit=wav_unit, flux_unit=flux_unit, linestyle='solid', lw=1)
            params = self._extract_model_meta(library, name)
            latex_labels = [self._latex_label(param) for param in params.keys()]

            #chi2 = np.nansum(((flux[unmasked_bands] - model_phot[unmasked_bands]) / flux_err[unmasked_bands])**2)
            results = self.get_physical_params(best_ix, self.star_tnorm[idx, best_ix])

            if results is not None:
                distance = results['distance']
                mass = results['mass']
                radius = results['radius']

            info_box = '\n'.join([f'{latex_labels[i]}: {params[param]}{self.param_unit(param):latex}' for i, param in enumerate(params.keys())])
            lower_info_box = rf'$\chi^2$: {self.star_min_chi2[idx]:.2f}\\n$\chi^2_\nu$: {self.star_min_chinu[idx]:.2f}\n'
            info_box = f'{pname}\nBest Fit: {library.replace("_", " ").title()}\n{info_box}\n{lower_info_box}'
            if results is not None:
                if library in self.parameter_overrides.keys():
                    grid = f'\nPhysical Parameters\nGrid: {str(self.parameter_overrides[library]["model"]).replace("_", " ").title()}\n'

                    if 'overrides' in results['info'].keys():
                        srtring = '\n'.join([f'{self._latex_label(key)}: {results["info"]["overrides"][key]}' for key in results["info"]["overrides"].keys() if key not in ['model']])
                        grid = f'{grid}{srtring}\n'

                else:
                    grid = ''

                lowest_info_box=f'{grid}Mass: {mass.to(u.Msun).to_string(format="latex", precision=3)}\nRadius: {radius.to_string(format="latex", precision=3)}\nDistance: {distance.to(u.kpc).to_string(format="latex", precision=3)}'
                # check other keys in results
                if len(results.keys()) > 3:
                    for key in results.keys():
                        if key not in ['mass', 'radius', 'distance', 'info']:
                            lowest_info_box = f'{lowest_info_box}\n{key}: {results[key].to_string(format="latex", precision=3)}'
                info_box = f'{info_box}\n{lowest_info_box}'
                self.plot_model_photometry(best_ix, ax=ax[0], norm = self.star_tnorm[idx, best_ix], color='navy', wav_unit=wav_unit, flux_unit=flux_unit, test_scale=test_scale, label = 'Distance Phot.')

            ax[0].text(1.02, 0.98, info_box, transform=ax[0].transAxes, fontsize=8, verticalalignment='top', path_effects=[pe.withStroke(linewidth=2, foreground='w')], bbox=dict(facecolor='w', alpha=0.5, edgecolor='black', boxstyle='square,pad=0.5'))
            ax[1].vlines(wavs[unmasked_bands], ((flux - model_phot) / flux_err)[unmasked_bands], 0, color='k', alpha=0.5, linestyle='dotted')
            ax[1].set_ylim(np.nanmin(((flux - model_phot) / flux_err)[unmasked_bands]) - 0.2, np.nanmax(((flux - model_phot)/flux_err)[unmasked_bands])+0.2)
        else:
            print(f"No best fit found for {idx=}!")

        ax[0].set_ylabel(f'Flux Density ({flux_unit:latex_inline})')
        ax[1].set_xlabel(f'Wavelength ({wav_unit:latex_inline})')
        ax[1].set_ylabel('Residuals')
        fig.subplots_adjust(hspace=0)
        ax[0].set_xlim(ax[0].get_xlim())
        ax[0].set_ylim(ax[0].get_ylim())
        if flux_unit == u.ABmag:
            ax[0].set_ylim(32, ax[0].get_ylim()[1])
        ax[1].hlines(0, wavs[0], wavs[-1], linestyle='--', color='k')
        ax[0].legend()

        return fig, ax

    def make_cat(
        self,
        save_path: Optional[str] = None,
        meta_names: Optional[List[str]] = model_param_names,
        error_model_columns: bool = False,
    ):
        '''Table of the best template per object. With error_model_columns=True it also holds
        m2lnl, logdet, nband and partial_coverage of the best template, and, after fit_like_eazy,
        the cross-evaluations (bd_chi2, gal_chi2_bdweights, bd_chi2_eazyweights, gal_chi2_eazyweights,
        their *_m2lnl, ez_chi2_best). Off by default, so existing catalogues keep their columns.'''
        best_template_libraries_names = np.array([self.get_template_name(i) for i in self.star_min_ix])
        best_library_names = best_template_libraries_names[:, 0]
        best_template_names = best_template_libraries_names[:, 1]
        if meta_names is not None:
            best_model_params = np.array([self.get_template_parameters(i) for i in self.star_min_ix])
            best_template_meta = {
                meta_name: np.array(
                    [
                        meta[meta_name] if meta_name in meta.keys() else np.nan
                        for meta in best_model_params
                    ]
                ).astype(model_param_dtypes[meta_name])
                for meta_name in meta_names
            }
            meta_dtypes = [model_param_dtypes[name] for name in meta_names]
        else:
            best_template_meta = {}
            meta_dtypes = []

        norm = np.array([self.star_tnorm[idx, best_ix] if best_ix != -1
            else -1 for idx, best_ix in enumerate(self.star_min_ix)])
        phot = np.array([norm[idx] * self.reduced_template_grid[best_ix]
            if best_ix != -1 else np.full(len(self.bands_to_fit), -1)
            for idx, best_ix in enumerate(self.star_min_ix)])
        assert phot.shape[1] == len(self.bands_to_fit)
        phot_data = {f"{band}_nJy": phot[:, i] for i, band in enumerate(self.bands_to_fit)}

        tab = Table(
            data = {
                "best_template": best_template_names,
                "best_library": best_library_names,
                "chi2": self.star_min_chi2,
                "red_chi2": self.star_min_chinu,
                "template_norm": norm,
                **best_template_meta,
                **phot_data,
            },
            dtype = [str, str, float, float, float] + meta_dtypes + list(np.full(phot.shape[1], float)),
        )

        if self.catalogue_ids is not None:
            tab['input_id'] = self.catalogue_ids

        if error_model_columns:
            tab['m2lnl'] = self.star_min_m2lnl
            tab['logdet'] = self.star_min_logdet
            tab['nband'] = self.star_min_nband
            tab['partial_coverage'] = self.star_min_partial
            comp = getattr(self, 'eazy_comparison', None)
            if comp is not None and len(comp['bd_chi2']) == len(tab):
                for key in ('bd_chi2', 'bd_m2lnl', 'gal_chi2_bdweights', 'gal_m2lnl_bdweights',
                            'bd_chi2_eazyweights', 'bd_m2lnl_eazyweights', 'gal_chi2_eazyweights',
                            'gal_m2lnl_eazyweights', 'ez_chi2_best'):
                    tab[key] = comp[key]

        meta = {
            "scaling_factor": self.default_scaling_factor,
            "library_path": self.library_path,
        }
        tab.meta = meta
        if save_path is not None:
            tab.write(save_path, overwrite = True)
        return tab

    def make_best_fit_SEDs(
        self,
        save_path: str,
        wav_unit: u.Unit = u.micron,
        flux_unit: u.Unit = u.nJy,
        IDs: Optional[List[int]] = None,
    ):
        # save as .h5
        if not save_path[-3:] == ".h5":
            save_path = f"{'.'.join(save_path.split('.')[:-1])}.h5"

        if not os.path.exists(save_path):

            if IDs is not None:
                assert len(IDs) == len(self.star_min_ix), \
                    "IDs must be the same length as the number of objects."
                IDs = np.array(IDs).astype(int)
            else:
                IDs = np.arange(len(self.star_min_ix)).astype(int)

            libraries = np.array([self.get_template_name(best_ix)[0]
                if not best_ix == -1 else "" for best_ix in self.star_min_ix])
            valid_library = libraries != ""
            unique_libraries = np.unique(libraries[valid_library])
            libraries_IDs = {library: [] for library in unique_libraries}
            libraries_SEDs = deepcopy(libraries_IDs)
            for idx, library in tqdm(
                enumerate(libraries),
                desc = f"Loading best fit SEDs for {repr(self)}",
                total = len(libraries),
                disable = not self.verbose,
            ):
                if library != "":
                    libraries_IDs[library].extend([IDs[idx]])
                    libraries_SEDs[library].extend(
                        [self.load_SED(self.star_min_ix[idx], idx, wav_unit = wav_unit, flux_unit = flux_unit)]
                    )

            with h5.File(save_path, "w") as f:

                for library in unique_libraries:
                    # ensure the length of arrays are all the same, if not zero pad from the start
                    SED_lengths = np.array([len(SED[0]) for SED in libraries_SEDs[library]])
                    while not all(SED_lengths[0] == SED_length for SED_length in SED_lengths):
                        # zero pad the shorter arrays
                        longest_length_indices = np.where(SED_lengths == max(SED_lengths))[0]
                        for i, (SED, length) in enumerate(zip(libraries_SEDs[library], SED_lengths)):
                            if i not in longest_length_indices:
                                # TODO: ensure mis-matching wavelengths occurs at the start
                                new_SED_wavs = libraries_SEDs[library][longest_length_indices[0]][0]
                                new_SED_fluxes = np.concatenate([np.zeros(SED_lengths[longest_length_indices[0]] - length), SED[1]])
                                # zero pad the shorter array starting from the start
                                libraries_SEDs[library][i] = (new_SED_wavs, new_SED_fluxes)
                        SED_lengths = np.array([len(SED[0]) for SED in libraries_SEDs[library]])
                        if all(SED_lengths[0] == SED_length for SED_length in SED_lengths):
                            break

                    # ensure all wavelengths are the same
                    consistent_wavelengths = all(
                        all(
                            np.array(libraries_SEDs[library][0][0].to(wav_unit).value)
                            == np.array(library_SEDs[0].to(wav_unit).value)
                        )
                        for library_SEDs in libraries_SEDs[library]
                    )
                    assert consistent_wavelengths
                    consistent_flux_lengths = all(
                        len(libraries_SEDs[library][0][1]) == len(library_SEDs[1])
                        for library_SEDs in libraries_SEDs[library]
                    )

                    # ensure the length of the fluxes is the same
                    assert consistent_flux_lengths

                    h5_lib = f.create_group(library)
                    h5_lib.create_dataset(
                        "IDs",
                        data = np.array(libraries_IDs[library]).astype(int),
                        compression = "gzip",
                        dtype = int,
                    )
                    h5_lib.create_dataset(
                        "wavs",
                        data = np.array(libraries_SEDs[library][0][0]).astype(np.float32),
                        compression = "gzip",
                        dtype = np.float32,
                    )
                    h5_lib.create_dataset(
                        "fluxes",
                        data = np.array(libraries_SEDs[library])[:, 1, :].astype(np.float32),
                        compression = "gzip",
                        dtype = np.float32,
                    )
                    h5_lib.attrs["wav_unit"] = wav_unit.to_string()
                    h5_lib.attrs["flux_unit"] = flux_unit.to_string()
                f.close()
        else:
            print(f"{save_path} already exists. Skipping.")

    def get_template_name(self, model_idx):
        if model_idx == -1:
            return "", ""
        else:
            # idx_ranges holds the libraries of the last combined grid (libraries_to_fit), which can be
            # a subset of self.libraries; looping over self.libraries raised KeyError in that case.
            for library in self.idx_ranges:
                if model_idx >= self.idx_ranges[library][0] and model_idx < self.idx_ranges[library][1]:
                    return library, self.template_names[library][model_idx - self.idx_ranges[library][0]]

    def load_SED(
        self,
        model_idx,
        input_idx,
        wav_unit = u.micron,
        flux_unit = u.nJy,
    ):
        library, name = self.get_template_name(model_idx)

        path = f'{self.library_path}/{library}/resampled/{name}'
        if library in EMPIRICAL_LIBRARIES and not os.path.exists(path):
            # Only the spectra of the empirical libraries ship; resample them on first use.
            self._convert_empirical_templates(self.library_path, library)

        best_fit_coefficients = self.star_tnorm[input_idx, model_idx]

        table = Table.read(path, format='ascii.ecsv', delimiter=' ', names=['wav', 'flux_nu'], units=[u.AA, u.erg/(u.cm**2*u.s*u.Hz)])
        table['flux_njy'] = best_fit_coefficients * table['flux_nu'].to(u.nJy) * self.scaling_factors[library]

        # spectral_density so f_lambda (or any non-f_nu) flux units work, not just f_nu ones (2026-11-13)
        return table["wav"].to(wav_unit), table['flux_njy'].to(
            flux_unit, equivalencies=u.spectral_density(table['wav'].quantity))


    def plot_best_template(self, model_idx, input_idx, ax=None, wav_unit=u.micron, flux_unit=u.nJy, **kwargs):

        wav, flux = self.load_SED(model_idx, input_idx, wav_unit=wav_unit, flux_unit=flux_unit)

        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=200)
            ax.set_xlabel(f'Wavelength ({wav_unit:latex_inline})')
            ax.set_ylabel(f'Flux Density ({flux_unit:latex_inline})')

        ax.plot(wav, flux, **kwargs)

    def _get_model_path_from_lib_name(self, library, name):
        return f'{self.library_path}/{library}/resampled/{name}'

    def get_template_parameters(self, model_idx):
        if model_idx == -1:
            return {}
        else:
            # idx_ranges holds the libraries of the last combined grid (libraries_to_fit), which can be
            # a subset of self.libraries; looping over self.libraries raised KeyError in that case.
            for library in self.idx_ranges:
                if model_idx >= self.idx_ranges[library][0] and model_idx < self.idx_ranges[library][1]:
                    return {key: values[model_idx - self.idx_ranges[library][0]] for key, values in self.template_parameters[library].items()}

    def _extract_model_meta(self, library, name):
        path = self._get_model_path_from_lib_name(library, name)
        table = Table.read(path, format='ascii.ecsv', delimiter=' ', names=['wav', 'flux_nu'], units=[u.AA, u.erg/(u.cm**2*u.s*u.Hz)])
        meta = table.meta
        return meta

    def color_color(self, x, y, libraries='all', unit=u.ABmag, filter_by=None,
                    show_fitted_galaxies=False, color_by=None, **kwargs):

        if libraries == 'all':
            libraries = self.libraries

        grid = self._build_combined_template_grid(libraries)

        # convert to AB mag

        if unit == u.ABmag:
            grid_converted = -2.5*np.log10(grid * 1e-9) + 8.9
        else:
            print('Warning: unit not recognized. Fluxes are arbitrary.')
            grid_converted = grid

        fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=200)

        # Create dictionary of views into filter_data with filter names as keys
        filter_idx = {band.split('.')[0]: i for i, band in enumerate(self.model_filters)}
        filter_idx = {band:i for i, band in enumerate(self.model_filters)}

        filter_data = {band: grid_converted[i] for band, i in filter_idx.items()}

        parser = FilterArithmeticParser()

        x_data = parser.parse_and_evaluate(x, filter_data)
        y_data = parser.parse_and_evaluate(y, filter_data)

        if filter_by is not None:
            filter_mask = parser.parse_and_evaluate(filter_by, filter_data).astype(bool)
            x_data = x_data[filter_mask]
            y_data = y_data[filter_mask]
            ax.set_title(f'Filtered by: {filter_by}')
        else:
            filter_mask = np.ones_like(x_data, dtype=bool)

        if color_by is not None:
            if color_by == 'libraries':
                ncolors = len(libraries)
                idxs = self.idx_ranges
                colors = plt.cm.viridis(np.linspace(0, 1, ncolors))
                for i, library in enumerate(libraries):
                    idx_range = range(idxs[library][0], idxs[library][1])
                    ax.scatter(x_data[idx_range], y_data[idx_range], color=colors[i], label=library.replace('_', ' ').title(), **kwargs)
            elif color_by in model_param_dtypes.keys():
                # Color by a model parameter. Need to assemble the parameter data for all libraries
                param_data = []
                for library in libraries:
                    param_data.append(self.template_parameters[library][color_by])
                param_data = np.concatenate(param_data)
                sc = ax.scatter(x_data, y_data, c=param_data[filter_mask], cmap='viridis', **kwargs)
                cbar = plt.colorbar(sc, ax=ax)
                cbar.set_label(self._latex_label(color_by))
            else:
                raise Exception(f'color_by {color_by} not recognized.')
        else:
            ax.scatter(x_data, y_data, **kwargs)
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        libraries_string = '\n'.join(libraries)

        if show_fitted_galaxies:
            if getattr(self, 'fnu', None) is None or getattr(self, 'efnu', None) is None or getattr(self, 'bands_to_fit', None) is None:
                raise Exception('No fitted galaxies to plot.')

            # need dictionary matching self.bands_to_fit and self.fnu
            band_data = self.fnu.T
            band_err = self.efnu.T

            band_data = {band: band_data[i] for i, band in enumerate(self.bands_to_fit)}
            band_err = {band: band_err[i] for i, band in enumerate(self.bands_to_fit)}

            if unit == u.ABmag:
                band_data = {band: -2.5*np.log10(band_data[band] * 1e-9) + 8.9 for band in band_data}
                band_err = {band: -2.5*np.log10(band_err[band] * 1e-9) + 8.9 for band in band_err}

            x_data = parser.parse_and_evaluate(x, band_data)
            y_data = parser.parse_and_evaluate(y, band_data)
        if color_by is not None and color_by != 'libraries':
            ax.text(0.05, 0.95, f'Libraries:\n{libraries_string}', transform=ax.transAxes, fontsize=8, verticalalignment='top', path_effects=[pe.withStroke(linewidth=2, foreground='w')])
        else:
            ax.legend()
        return fig, ax

    def filter_template_grid_by_parameter(self, parameter, value, exclude_unparametrized=True, combine='and'):
        '''
        TODO: FINISH THIS

        Filter the template grid by a parameter value. E.g. filter by temperature, log g, etc.

        Parameters
        ----------
        parameter : str or list of parameters - if allowing multiple parameters to be filtered by - then provide a list of parameters and values of the same length
            Parameter to filter by.
        value : float, string, list of allowed values or tuple range. - specific strings with special behaviour are 'T', 'L' and 'Y' which
        refer to temperature ranges for T dwarfs, L dwarfs and Y dwarfs respectively.
            Value to filter by.
        exclude_unparametrized : bool, optional
            Exclude templates that do not have the parameter. The default is True.
        combine: str, optional
            If filtering by multiple parameters, how to combine the filters. Options are 'and' and 'or'. The default is 'and'.


        Returns
        -------
        filtered_grid : np.ndarray
            Filtered template grid.
        '''

        param_aliases = {'temp': ['t', 'teff', 'temperature', 't_eff', 'temp'],
                        'log_g':['g', 'logg', 'gravity', 'log_g', 'log_g'],
                        'met':['Z', 'metallicity', 'zmet', 'met'],
                        'co':['c/o', 'co', 'c_o', 'co_ratio'],
                        'f':['f', 'fparam', 'f_param']}


        if type(parameter) is not list:
            parameter = [parameter]
            value = [value]

        assert len(parameter) == len(value), 'Length of parameters and values must be the same.'

        global_mask = np.ones(len(self.combined_template_grid), dtype=bool)

        temp_ranges = {'T':(575, 1200), 'Y':(275, 550), 'L':(1300, 2400)}

        for param, val in zip(parameter, value):

            param_use = param_aliases.get(param.lower(), param.lower())

            # common aliases

            if param.lower() in ['teff', 'temp', 'T']:
                if type(value) is str:
                    value = temp_ranges[value.upper()]
                mask = (self.template_parameters['teff'] >= value[0]) & (self.template_parameters['teff'] <= value[1])

    def wavelength_range_of_template(self, library, name):
        path = f'{self.library_path}/{library}/resampled/{name}'
        table = Table.read(path, format='ascii.ecsv', delimiter=' ', names=['wav', 'flux_nu'])
        return table['wav'].min()*u.AA, table['wav'].max()*u.AA


    def add_min_max_wavelengths_to_h5(self, library, output_file_name='photometry_grid.hdf5'):
        mins = []
        maxs = []

        for name in self.template_names[library]:
            min_wav, max_wav = self.wavelength_range_of_template(library, name)
            mins.append(min_wav.to(u.um).value)
            maxs.append(max_wav.to(u.um).value)

            model_file_name = f'{library}_{output_file_name}'
            file_path = f'{self.library_path}/{model_file_name}'

        with h5.File(file_path, 'a') as f:
            f.create_dataset('range/min_wav', data=mins)
            f.create_dataset('range/max_wav', data=maxs)

    def wavelength_range_of_library(self, library):
        min_wav = np.max(self.template_ranges[library], axis=0)[0]
        max_wav = np.min(self.template_ranges[library], axis=0)[1]
        #print(min_wav, max_wav)
        return min_wav, max_wav

    def extreme_wavelength_range_of_library(self, library):
        return np.array(model_wavelength_ranges[library]) * u.um

    def wavelength_range_of_bands(self, bands):
        wav_range = [self.filter_ranges[band] for band in bands]
        wav_range = np.ndarray.flatten(np.array(wav_range)) * u.AA
        return wav_range.min().to(u.um), wav_range.max().to(u.um)


    def create_stellar_interpolator(self, table, method='linear'):
        """
        Create interpolators for stellar parameters from a Table with columns:
        Teff, logg, mass, radius
        
        Args:
            table (astropy.table.Table): Table with columns Teff, logg, mass, radius
            
        Returns:
            tuple: (mass_interpolator, radius_interpolator) - RegularGridInterpolator objects
        """
        # Get unique temperature and log_g values to create the grid
        temp_unique = np.sort(np.unique(table['temp']))
        logg_unique = np.sort(np.unique(table['log_g']))

        # Check if grid is regular
        if len(temp_unique) * len(logg_unique) != len(table):
            print(f"Warning: Data may not form a regular grid! Expected {len(temp_unique) * len(logg_unique)} points, got {len(table)}")

        # Create empty 2D arrays for mass and radius
        mass_grid = np.full((len(temp_unique), len(logg_unique)), np.nan)
        radius_grid = np.full((len(temp_unique), len(logg_unique)), np.nan)

        # Create dictionaries to map values to indices
        temp_to_idx = {temp: i for i, temp in enumerate(temp_unique)}
        logg_to_idx = {logg: i for i, logg in enumerate(logg_unique)}

        # Fill the grids with values
        for row in table:
            i = temp_to_idx[row['temp']]
            j = logg_to_idx[row['log_g']]
            mass_grid[i, j] = row['mass']
            radius_grid[i, j] = row['radius']

        # Delete any rows or columns where less than 10% of the values are filled

        idx_to_remove = []
        for i in range(len(temp_unique)):
            if np.isnan(mass_grid[i]).sum() > 0.9 * len(logg_unique):
                mass_grid[i] = np.nan
                radius_grid[i] = np.nan
                idx_to_remove.append(i)
                print(f"Removing temperature value {temp_unique[i]}")

        temp_unique = np.delete(temp_unique, idx_to_remove)

        idx_to_remove = []
        for j in range(len(logg_unique)):
            if np.isnan(mass_grid[:, j]).sum() > 0.9 * len(temp_unique):
                mass_grid[:, j] = np.nan
                radius_grid[:, j] = np.nan
                idx_to_remove.append(j)
                print(f"Removing log g value {logg_unique[j]}")

        logg_unique = np.delete(logg_unique, idx_to_remove)

        # Delete all all NaN rows and columns
        mass_grid = mass_grid[~np.all(np.isnan(mass_grid), axis=1)]
        mass_grid =  mass_grid[:, ~np.all(np.isnan(mass_grid), axis=0)]

        radius_grid = radius_grid[~np.all(np.isnan(radius_grid), axis=1)]
        radius_grid =  radius_grid[:, ~np.all(np.isnan(radius_grid), axis=0)]

        # Create interpolators for mass and radius
        mass_interpolator = RegularGridInterpolator(
            (temp_unique, logg_unique), mass_grid,
            bounds_error=False, fill_value=None, method = method,
        )

        radius_interpolator = RegularGridInterpolator(
            (temp_unique, logg_unique), radius_grid,
            bounds_error=False, fill_value=None, method = method,
        )

        return mass_interpolator, radius_interpolator, (temp_unique, logg_unique)


    def visualize_grid(self, table, temp_unique, logg_unique, mass_interp, radius_interp, plot_name = 'stellar_parameters_visualization.png'):
        """
        Create visualization of the interpolation grid and results
        """
        # Create a finer grid for visualization
        temp_fine = np.linspace(temp_unique.min(), temp_unique.max(), 300)
        logg_fine = np.linspace(logg_unique.min(), logg_unique.max(), 100)
        temp_grid, logg_grid = np.meshgrid(temp_fine, logg_fine)

        # Interpolate mass and radius on fine grid
        mass_fine, radius_fine = self.interpolate_stellar_parameters(
            temp_grid.flatten(), logg_grid.flatten(), mass_interp, radius_interp
        )
        mass_fine = mass_fine.reshape(temp_grid.shape)
        radius_fine = radius_fine.reshape(temp_grid.shape)

        # Create figure with subplots
        fig = plt.figure(figsize=(15, 10), facecolor='white', dpi=200)

        # Plot 1: Mass contour plot
        ax1 = fig.add_subplot(221)
        contour1 = ax1.contourf(temp_fine, logg_fine, mass_fine, 20, cmap='viridis', norm=LogNorm())
        ax1.set_xlabel('Effective Temperature (K)')
        ax1.set_ylabel('log g')
        ax1.set_title('Stellar Mass (M♃) Contour Plot')
        ax1.set_xlim(temp_unique.min(), temp_unique.max())
        ax1.set_ylim(logg_unique.min(), logg_unique.max())
        plt.colorbar(contour1, ax=ax1, label='Mass (M♃)')

        # Add data points to mass plot
        ax1.scatter(table['temp'], table['log_g'], c='red', s=10, alpha=0.5)

        # Plot 2: Radius contour plot
        ax2 = fig.add_subplot(222)
        contour2 = ax2.contourf(temp_fine, logg_fine, radius_fine, 20, cmap='plasma')
        ax2.set_xlabel('Effective Temperature (K)')
        ax2.set_ylabel('log g')
        ax2.set_title('Stellar Radius (R☉) Contour Plot')
        ax2.set_xlim(temp_unique.min(), temp_unique.max())
        ax2.set_ylim(logg_unique.min(), logg_unique.max())
        plt.colorbar(contour2, ax=ax2, label='Radius (R☉)')

        # Plot 3: 3D surface plot for Mass
        ax3 = fig.add_subplot(223, projection='3d')
        surf1 = ax3.plot_surface(temp_grid, logg_grid, mass_fine, cmap='viridis', alpha=0.8)
        ax3.set_xlabel('Effective Temperature (K)')
        ax3.set_ylabel('log g')
        ax3.set_zlabel('Mass (M♃)')
        ax3.set_title('Stellar Mass 3D Surface')

        # Plot 4: 3D surface plot for Radius
        ax4 = fig.add_subplot(224, projection='3d')
        surf2 = ax4.plot_surface(temp_grid, logg_grid, radius_fine, cmap='plasma', alpha=0.8)
        ax4.set_xlabel('Effective Temperature (K)')
        ax4.set_ylabel('log g')
        ax4.set_zlabel('Radius (R☉)')
        ax4.set_title('Stellar Radius 3D Surface')

        plt.tight_layout()
        plt.savefig(plot_name, dpi=300)
        plt.close(fig)

        print(f"Grid visualization saved to {plot_name}")


    def plot_brown_dwarf_locations(self, ra, dec, distances=None,
                            idxs='all', coord_system='galactic', plot_3d=False, ax=None,
                            mw_fit_kwargs={'radius':10 * u.kpc,
                                        'unit':u.kpc,
                                        'coord':"galactocentric",
                                        'annotation':True,
                                        'figsize':(10, 8)},
                             **kwargs):

        assert idxs is not None or distances is not None, 'Provide either an index or a distance.'
        assert type(distances) is u.Quantity if distances is not None else True, 'Distance must be a Quantity.'
        assert coord_system in ['galactic', 'equatorial', 'galactocentric'], 'Coordinate system must be either galactic, galactocentric or equatorial.'
        assert len(ra) == len(dec), 'RA and Dec must be the same length.'

        if idxs == 'all':
            idxs = np.arange(len(ra))

        if distances is None and idxs is not None:
            assert hasattr(self, 'star_min_ix'), 'Fit the catalogue first.'
            assert hasattr(self, 'star_tnorm'), 'Fit the catalogue first.'

            distances = [self.get_physical_params(self.star_min_ix[idx], self.star_tnorm[idx, self.star_min_ix[idx]])['distance'] for idx in idxs]

        assert len(idxs) > 0 and len(ra) > 0 and len(dec) > 0 and len(distances) > 0, 'No valid data provided.'

        fig = None
        if ax is None:
            fig = plt.figure(figsize=(6, 4), dpi=200, facecolor='white')
            if plot_3d:
                ax = fig.add_subplot(111, projection='3d')
            else:
                ax = fig.add_subplot(111)

        coords_icrs = SkyCoord(ra=ra, dec=dec, distance=distances, frame='icrs')

        if coord_system == 'galactic':
            coords_galactic = coords_icrs.galactic
            ax.scatter(coords_galactic.l, coords_galactic.b, **kwargs)

        elif coord_system == 'galactocentric':
            print(distances)

            coords_galactocentric = coords_icrs.transform_to(Galactocentric)

            dummy = SkyCoord(ra=10*u.deg, dec=10*u.deg, distance=0*u.pc, frame='icrs')
            coords_galactocentric_dummy = dummy.transform_to(Galactocentric)

            if plot_3d:
                ax.scatter(coords_galactocentric.x, coords_galactocentric.y, coords_galactocentric.z, **kwargs)
                ax.scatter(coords_galactocentric_dummy.x, coords_galactocentric_dummy.y, coords_galactocentric_dummy.z, c='yellow', marker='*', label='Sun')

                ax.set_xlabel('X (pc)')
                ax.set_ylabel('Y (pc)')
                ax.set_zlabel('Z (pc)')



                # Add offset circle for thin disk at +- 400 pc
                import mpl_toolkits.mplot3d.art3d as art3d
                from matplotlib.patches import Circle

                disks = [0, 400, -400, 1300, -1300]
                colors = ['b', 'g', 'g', 'r', 'r']
                for thi,c in zip(disks, colors):
                    circ = Circle((0, 0), coords_galactocentric_dummy.galcen_distance.to(u.pc).value, color=c, alpha=1, fill=False)
                    ax.add_patch(circ)
                    art3d.pathpatch_2d_to_3d(circ, z=thi, zdir="z")

            else:

                try:

                    from mw_plot import MWFaceOn
                    plt.close()

                    ax = MWFaceOn(

                        **mw_fit_kwargs
                    )
                    # plot solar system
                      # turn off legend
                    ax.scatter(-1*coords_galactocentric_dummy.x, coords_galactocentric_dummy.y, c='yellow', marker='*', label='Sun')

                    ax.ax.legend().set_visible(False)
                except ImportError:
                    pass

                ax.scatter(-1*coords_galactocentric.x, coords_galactocentric.y, **kwargs)

        return ax



# To Do
# Distances based on normalization - done
# Plotting on galactic coordinates if ra and dec are provided - done
# Filtering templates by stellar class - in progress



class FilterArithmeticParser:
    """
    Parser for filter arithmetic expressions including comparisons.
    Supports operations like:
    - Basic arithmetic: +, -, *, /
    - Comparisons: <, >, <=, >=, ==, !=
    - Parentheses for grouping
    - Constants and coefficients
    
    Examples:
        "F356W + F444W"           -> filter addition
        "F356W > 0.5"             -> boolean mask where filter > 0.5
        "F356W / F444W >= 1.2"    -> boolean mask for color cut
    """

    def __init__(self):
        # Added comparison operators to the map
        self.operators = {
            '+': operator.add,
            '-': operator.sub,
            '*': operator.mul,
            '/': operator.truediv,
            '>': operator.gt,
            '<': operator.lt,
            '>=': operator.ge,
            '<=': operator.le,
            '==': operator.eq,
            '!=': operator.ne
        }

        # Updated regex:
        # 1. Identifiers: [A-Za-z_][A-Za-z0-9_.]*
        # 2. Numbers: \d+(?:\.\d+)?
        # 3. Multi-char operators: <=, >=, ==, != (Must come before single chars)
        # 4. Single-char operators: <, >, +, -, *, /, (, )
        self.pattern = r'([A-Za-z_][A-Za-z0-9_.]*|\d+(?:\.\d+)?|<=|>=|==|!=|[<>\+\-\*\/\(\)])'

    def tokenize(self, expression: str) -> List[str]:
        """Convert string expression into list of tokens."""
        tokens = re.findall(self.pattern, expression)
        return [token.strip() for token in tokens if token.strip()]

    def is_number(self, token: str) -> bool:
        """Check if token is a number."""
        try:
            float(token)
            return True
        except ValueError:
            return False

    def is_filter(self, token: str) -> bool:
        """Check if token is a filter name."""
        # Regex matches standard variable names
        return bool(re.match(r'^[A-Za-z_][A-Za-z0-9_.]*$', token))

    def evaluate(self, tokens: List[str], filter_data: Dict[str, Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        """
        Evaluate a list of tokens using provided filter data.
        
        Args:
            tokens: List of tokens from the expression
            filter_data: Dictionary mapping filter names to their values
            
        Returns:
            Result of the arithmetic or comparison operations (float or array)
        """
        output_stack = []
        operator_stack = []

        # Updated precedence:
        # Level 3: Multiplication/Division
        # Level 2: Addition/Subtraction
        # Level 1: Comparisons (lowest priority, evaluated last)
        precedence = {
            '*': 3, '/': 3,
            '+': 2, '-': 2,
            '>': 1, '<': 1, '>=': 1, '<=': 1, '==': 1, '!=': 1
        }

        i = 0
        while i < len(tokens):
            token = tokens[i]

            if token == '(':
                operator_stack.append(token)

            elif token == ')':
                while operator_stack and operator_stack[-1] != '(':
                    self._apply_operator(operator_stack, output_stack, filter_data)
                operator_stack.pop()  # Remove '('

            elif token in self.operators:
                # While top of stack has greater or equal precedence, apply it
                while (operator_stack and operator_stack[-1] != '(' and
                       precedence.get(operator_stack[-1], 0) >= precedence[token]):
                    self._apply_operator(operator_stack, output_stack, filter_data)
                operator_stack.append(token)

            else:  # Number or filter name
                if self.is_number(token):
                    value = float(token)
                elif self.is_filter(token):
                    if token not in filter_data:
                        raise ValueError(f"Filter {token} not found in provided data")
                    value = filter_data[token]
                else:
                    raise ValueError(f"Invalid token: {token}")
                output_stack.append(value)

            i += 1

        while operator_stack:
            self._apply_operator(operator_stack, output_stack, filter_data)

        if len(output_stack) != 1:
            raise ValueError("Invalid expression")

        return output_stack[0]

    def _apply_operator(self, operator_stack: List[str], output_stack: List[Union[float, np.ndarray]],
                       filter_data: Dict[str, Union[float, np.ndarray]]) -> None:
        """Apply operator to the top two values in the output stack."""
        op_symbol = operator_stack.pop()
        right = output_stack.pop()
        left = output_stack.pop()
        
        # Apply the operator function (e.g., operator.add, operator.lt)
        result = self.operators[op_symbol](left, right)
        output_stack.append(result)

    def parse_and_evaluate(self, expression: str, filter_data: Dict[str, Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        """
        Parse and evaluate a filter arithmetic expression.
        
        Args:
            expression: String containing the filter arithmetic expression
            filter_data: Dictionary mapping filter names to their values
            
        Returns:
            Result of evaluating the expression
        """
        tokens = self.tokenize(expression)
        return self.evaluate(tokens, filter_data)

def iterate_model_parameters(model_parameters: Dict[str, Dict[str, List[Any]]],
                           model_name: str = None) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """
    Iterate over all parameter combinations for specified model(s) in model_parameters.
    
    Args:
        model_parameters: Nested dictionary of model parameters
        model_name: Specific model to iterate over. If None, iterate over all models.
    
    Returns:
        Iterator yielding tuples of (model_name, parameter_combination)
        where parameter_combination is a dictionary of parameter names and values
    
    Example:
        for model, params in iterate_model_parameters(model_parameters, "sonora_bobcat"):
            print(f"Model: {model}")
            print(f"Temperature: {params['temp']}")
            print(f"Surface gravity: {params['log_gs']}")
            # etc...
    """
    models_to_iterate = [model_name] if model_name else model_parameters.keys()

    for model in models_to_iterate:
        if model not in model_parameters:
            raise ValueError(f"Model {model} not found in model_parameters")

        # Get parameter names and their possible values
        params = model_parameters[model]
        param_names = list(params.keys())
        param_values = list(params.values())

        # Use itertools.product to generate all combinations
        for combination in product(*param_values):
            # Create dictionary of parameter names and their values for this combination
            param_dict = dict(zip(param_names, combination))
            yield model, param_dict

def find_bands(table, flux_wildcard='FLUX_APER_*_aper_corr'):#, error_wildcard='FLUXERR_APER_*_loc_depth'):
    # glob-like matching for column names
    flux_columns = fnmatch.filter(table.colnames, flux_wildcard)
    # get the band names from the column names
    flux_split = flux_wildcard.split('*')
    flux_bands = [col.replace(flux_split[0], '').replace(flux_split[1], '') for col in flux_columns]
    return flux_bands

def provide_phot(table, bands=None, flux_wildcard='FLUX_APER_*_aper_corr_Jy', error_wildcard='FLUXERR_APER_*_loc_depth_10pc_Jy', min_percentage_error=0.1, flux_unit=u.Jy, multi_item_columns_slice=None):

    if bands is None:
        bands = find_bands(table)

    flux_columns = [flux_wildcard.replace('*', band) for band in bands]
    error_columns = [error_wildcard.replace('*', band) for band in bands]

    assert all([col in table.colnames for col in flux_columns]), f'Flux columns {flux_columns} not found in table'
    assert all([col in table.colnames for col in error_columns]), f'Error columns {error_columns} not found in table'

    if multi_item_columns_slice is not None:
        raise NotImplementedError('Do this I guess.')

    fluxes = structured_to_unstructured(table[flux_columns].as_array()) * flux_unit
    errors = structured_to_unstructured(table[error_columns].as_array()) * flux_unit

    mask = ((errors / fluxes) < min_percentage_error) & (fluxes > 0)
    errors[mask] = fluxes[mask] * min_percentage_error

    return fluxes, errors
