# Auroral Records and Solar Cycle
> Recovering the solar cycle from medieval Korean and Chinese auroral records using point-process models.

**Full report:** [Auroral_Records_and_Solar_Cycle.pdf](https://github.com/pnnhat/Auroral-Records-and-Solar-Cycle/blob/main/paper/Auroral_Records_and_Solar_Cycle.pdf)

**Data sources:** Korean (Goryeo and Joseon) and Chinese dynastic auroral records compiled from historical chronicles. See [`data/`](https://github.com/pnnhat/Auroral-Records-and-Solar-Cycle/tree/main/data) and the reference papers in [`paper/`](https://github.com/pnnhat/Auroral-Records-and-Solar-Cycle/tree/main/paper).

## Table of Contents
- [Project Objective](#project-objective)
- [Methods at a Glance](#methods-at-a-glance)
- [Key Results (with Figures)](#key-results)
- [Interpretation in One Paragraph](#interpretation-in-one-paragraph)
- [Repository Layout](#repository-layout)

## Project Objective
Before the telescopic sunspot record began popular around 1610, the main measure for solar activity is the historical aurora. Low-latitude red auroras are triggered by geomagnetic storms that cluster near solar maximum, so a long, systematic catalogue of sightings carries a record of the solar cycle. This project asks whether the **~11-year Schwabe cycle is statistically recoverable** from sparse medieval East Asian auroral records, and estimates the dominant period using methods that make as few assumptions about the event rate as possible. The Korean record used here holds **788 events over 992–1779 CE** (roughly 787 years).

## Methods at a Glance
The analysis runs in four stages, from a model-free look at the data to a full probabilistic model and back to model-free confirmation.

- **Exploratory (no model):** Annual count and magnitude weighted series, Lomb–Scargle periodograms, and Monte Carlo significance levels from 10,000 surrogate records.
- **Simulation (feasibility):** Events simulated from a known non-homogeneous Poisson process (NHPP) by CDF inversion, then recovered. Injection-and-recovery tests give the minimum number of events needed to pin the period within ±0.5 yr (N₉₀, N₉₅), plus a one- vs two-harmonic misspecification check.
- **Real-data model (NHPP + MCMC):** Events modelled as an NHPP with intensity `λ(t) = exp(β₀ + β₁ sin(ωt + φ))`. Parameters sampled with `emcee`; the period posterior read off the marginal for `P`.
- **Model-free estimators:** **Bartlett point-process periodogram** and the **Quinn, Clarkson & McKilliam modified least-squares (SSMOD)** estimator, both working directly on event times with no rate model.

## Key Results

### Data Overview

<p align="center">
  <img src="https://github.com/pnnhat/Auroral-Records-and-Solar-Cycle/blob/main/plots/histogram_fulldata.png" alt="Korean record histogram" width="750"><br>
  <em>Korean auroral records per year with a smoothed envelope. Grand solar minima (Oort, Wolf, Spörer, Maunder) are marked. Activity is sparse and clustered, with the densest run of events in the late 1500s and 1600s.</em>
</p>

<p align="center">
  <img src="https://github.com/pnnhat/Auroral-Records-and-Solar-Cycle/blob/main/plots/histogram%2Bkde.png" alt="Korean and Chinese records" width="750"><br>
  <em>Korean (top) and Chinese (bottom) records with kernel-density envelopes, Maunder Minimum shaded. The two catalogues cover different baselines, so each is treated as its own series.</em>
</p>

### Exploratory Periodogram

<p align="center">
  <img src="https://github.com/pnnhat/Auroral-Records-and-Solar-Cycle/blob/main/plots/periodogram_fulldata.png" alt="Lomb-Scargle periodogram" width="650"><br>
  <em>Lomb–Scargle periodogram of the magnitude-weighted annual series. Power is dominated by a long ~80–90 yr envelope tied to the spacing of grand minima. The decadal band near 10 yr is resolved directly with the event-time methods below.</em>
</p>

### Real-Data NHPP Posterior

<p align="center">
  <img src="https://github.com/pnnhat/Auroral-Records-and-Solar-Cycle/blob/main/plots/corner_plot_realdata.png" alt="MCMC corner plot" width="600"><br>
  <em>Posterior for the sinusoidal NHPP fit to the Korean record. The period marginal concentrates at <strong>P = 9.935 (±0.011) yr</strong>, with amplitude β₁ ≈ 0.45 confirming a real modulation of the event rate. Trace plots are in <a href="https://github.com/pnnhat/Auroral-Records-and-Solar-Cycle/blob/main/plots/trace_plot_realdata.png">plots/trace_plot_realdata.png</a>.</em>
</p>

### Model-Free Estimators

<p align="center">
  <img src="https://github.com/pnnhat/Auroral-Records-and-Solar-Cycle/blob/main/plots/ppp%2Bmlsp.png" alt="Point-process and modified-LLS periodograms" width="750"><br>
  <em>Left: Bartlett point-process periodogram, dominant peak at P = 9.937 yr. Right: normalised Quinn SSMOD, minimum at P = 9.919 yr. The dashed line marks 11 yr for reference. Neither method assumes a rate model.</em>
</p>

### Period Estimates Agree Near 9.9 Years

| Method | Assumes rate model | Period estimate |
|---|:---:|---:|
| NHPP posterior (MCMC) | Yes | **9.935 ± 0.011 yr** |
| Bartlett point-process periodogram | No | **9.937 yr** |
| Quinn modified least-squares (SSMOD) | No | **9.919 yr** |

The characteristic period resolution for a record of this length is roughly `ΔP ≈ P²/T ≈ 0.13 yr`, so the closely spaced peaks in the periodograms are expected structure rather than competing signals.

## Interpretation in One Paragraph
Three independent methods place the dominant periodicity of the Korean auroral record near 9.9 years, and the two model-free estimators reach that value without assuming anything about how the event rate behaves. The agreement between a full Bayesian NHPP fit and the phase-based estimators is the central result, because it shows the signal is not an artefact of the sinusoidal rate model. The recovered period sits a little below the canonical 11-year Schwabe value, consistent with earlier findings of shorter apparent cycles in pre-telescopic and Maunder-era auroral records. The record is sparse and strongly clustered, so most of the usable signal comes from the dense late-1500s to 1600s epoch, and period estimates outside that stretch are correspondingly uncertain. Taken together, the analysis supports the conclusion that a decadal solar cycle is detectable in medieval Korean auroras, with a dominant period close to ten years.

## Repository Layout
```
.
├── 01_exploratory.py          # Part 1: histograms, Lomb–Scargle, Monte Carlo significance
├── 02_simulation.py           # Part 2: NHPP simulation, injection/recovery, N90/N95
├── 03_real_data.py            # Part 3: NHPP fit to the Korean record (MCMC) + diagnostics
├── 04_periodogram_methods.py  # Part 4: Bartlett periodogram + Quinn modified least-squares
├── helpers.py                 # Shared library: NHPP model, sampler, likelihoods, emcee
├── diagnostics.py             # Validation: profile likelihood, windowed scan, SBC, epoch PPC
├── data/                      # Korean and Chinese auroral records (+ source PDFs)
├── paper/                     # Report, draft, and reference papers
└── plots/                     # Figures and animations
```

## References
- M. S. Bartlett, "The Spectral Analysis of Point Processes," *J. R. Stat. Soc. B*, 25(2), 264–296, 1963.
- B. G. Quinn, I. V. L. Clarkson, R. G. McKilliam, "Estimating Period from Sparse, Noisy Timing Data," *IEEE SSP Workshop*, 2012.
- B. G. Quinn, I. V. L. Clarkson, R. McKilliam, "On the Periodogram Estimator of Period from Sparse, Noisy Timing Data," *IEEE Trans. Signal Process.*, 61(17), 2013.
