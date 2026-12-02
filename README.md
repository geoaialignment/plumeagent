# PlumeAgent v1.0.0

PlumeAgent is the code of a large language model agent whose tools attribute methane plume heads detected by the EMIT imaging spectrometer to named landfills, together with the verifier, the semi-synthetic twin used to score the agent, the scoring and the figure code. It accompanies the article "EMIT landfill twin: one tool sentence made two LLM agents withhold every quality-flagged plume origin" (submitted to Environmental Modelling & Software).

- Developers: Jangwon Park, Taeyu Kim and Eungyu Park (GeoAI Alignment, Inc.)
- Contact: Eungyu Park, park.eungyu@gmail.com
- Archived code: https://doi.org/10.5281/zenodo.24749808 (this public release; all versions: https://doi.org/10.5281/zenodo.24239997)
- Data: https://doi.org/10.5281/zenodo.24362308 (CC BY 4.0; OpenStreetMap-derived outlines under ODbL 1.0)
- Language: Python (tested with Python 3.11, numpy 2.4.6, scipy 1.17.1, shapely 2.2.0, pyproj 3.7.2)

## Licence

The source code is publicly available under the PolyForm Strict License 1.0.0 (`LICENSE.md`). It may be used for any noncommercial purpose, including verifying the article and noncommercial research. It may not be redistributed, changed or used to make new works, and it may not be used commercially, without written permission from GeoAI Alignment, Inc. This is a source-available licence, not an open-source licence. The data are licensed separately (see the data record). Third-party data (EMIT, ERA5, OpenStreetMap) and software (MicroHH, the MAPL-EMIT detector) remain under their own licences and are not included here.

## Getting the data and running the scripts

1. Download every file of the data record https://doi.org/10.5281/zenodo.24362308 into the root of this repository and unzip each `.zip` file there. The archives unpack into `inputs/`, `agent_evaluation/`, `factorial_analysis/`, `physical_basis/`, `interface_test/`, `third_model/`, `heldout/`, `holdout/`, `releases/`, `reference_outputs/` and `amendment/`, next to `code/`.
2. Rebuild the study layout in an empty directory: `python make_layout.py /path/to/empty_dir`.
3. Run the commands listed in `PACKAGE_README.md` from that directory with `PYTHONPATH=src`. `PACKAGE_README.md` lists the command that regenerates each table and figure of the article and what cannot be regenerated without paid model access or upstream data.

The code in this repository is byte-identical to the code in PlumeAgent v1.0.0 as archived on Zenodo on 15 November 2026.
