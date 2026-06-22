# Which Aquifers Move Earth's Pole

Code, derived data, and manuscript source for:

> J. M. Hyman, *Which Aquifers Move Earth's Pole: Regional Attribution and
> Conservation Leverage of Groundwater Depletion.* Submitted to *Geophysical
> Research Letters* (2026).

The study resolves the groundwater-driven polar-motion signal aquifer by aquifer,
separating each region's contribution into a mass channel and a geometry channel, and
defines a per-system **conservation leverage** governed by a simple analytical sign
criterion: whether easing depletion in an aquifer would slow or speed the pole's drift
is set by its position relative to the net drift, not by its size.

## Repository layout

```
code/         analysis scripts
  realdata_attribution.py     per-aquifer attribution from published rates
  conservation_leverage.py    conservation-leverage values and the sign criterion
  make_leverage_map.py        leverage-field map figure
  regen_figs.py               regenerate the manuscript figures
  gldas_analysis.py           GLDAS-2.2 observation-assimilated cross-check
  gldas_eff_compare.py        mid-latitude efficiency comparison for the cross-check
data/         derived data products (CC-BY 4.0)
  conservation_leverage_hardened.csv         per-system Delta_k at r = 500/600/800 km
  gridded_aquifer_attribution_1993_2010.csv  gridded attribution by system
  aquifer_dataset_sourced.csv                compiled published depletion rates (Table 1)
  realdata_summary.json                      results summary (rankings, shares)
manuscript/   LaTeX source + figures for the letter and Supporting Information
tests/        reproduction checks (standard library only)
CITATION.cff  how to cite
LICENSE       MIT (code) + CC-BY 4.0 note (data)
```

## Reproduce

```bash
python tests/test_reproduce.py
```

This verifies the paper's central, field-independent claims directly from the derived
data: the 90-degree sign criterion, the stability of every system's sign across
partition radii (500/600/800 km), and that the South Asian systems lead the avertable
drift. The figure and attribution scripts in `code/` require `numpy`, `pandas`, and
`matplotlib`.

## Data provenance

- **Derived products** (`data/`) are produced by the code here and are released under
  CC-BY 4.0.
- **PCR-GLOBWB groundwater depletion field** (the gridded input analyzed in the study)
  is third-party data from Wada et al. and is **not redistributed** here; it is available through those original studies (Wada et al., 2010, 2012).
- **Benchmark polar-motion excitation products** are from the Open Science Framework
  repository associated with Seo et al. (2023).
- **GLDAS-2.2 groundwater storage** is publicly available from the NASA Goddard Earth
  Sciences Data and Information Services Center (GES DISC).

## Status / provisional numbers

The numerical values reflect the 1993--2010 depletion field and are provisional pending
a planned field update. The **field-independent structure** (the governing equations,
the signs, and the 90-degree rule) is settled; **field-dependent magnitudes** (headline
numbers, per-system leverage values, the net direction) will be re-verified after the
field update.

## License and citation

**This release:** archive v1.0.0 (manuscript source v54), 2026-06-20.

Code: MIT. Data: CC-BY 4.0. See `LICENSE` (code), `DATA_LICENSE` (data), and
`CITATION.cff`. An archived snapshot is deposited at Zenodo
(DOI: 10.5281/zenodo.XXXXXXX, assigned on deposit).

To cite the article:

```bibtex
@article{hyman2026aquifers,
  author  = {Hyman, James M.},
  title   = {Which Aquifers Move Earth's Pole: Regional Attribution and
             Conservation Leverage of Groundwater Depletion},
  journal = {Geophysical Research Letters},
  year    = {2026},
  note    = {Submitted}
}
```

To cite this code and derived data:

```bibtex
@software{hyman2026aquifers-software,
  author = {Hyman, James M.},
  title  = {Which Aquifers Move Earth's Pole: Regional Attribution and
            Conservation Leverage of Groundwater Depletion --- code and derived data},
  year   = {2026},
  url    = {https://github.com/machyman/hyman2026aquifers},
  note   = {Version 1.0.0; DOI 10.5281/zenodo.XXXXXXX to be assigned on deposit}
}
```
