# Which grid-queue projects get built?

A machine learning screen that estimates how likely a US power project in a grid connection queue is to reach commercial operation, built on 15,638 projects from Berkeley Lab's *Queued Up* dataset.

**[Try the screening tool](https://chinwokem123-sketch.github.io/grid-queue-model/)** · **[Read the memo (PDF)](Grid_Queue_Memo.pdf)**

![Screening tool: pick a project's region, technology, size, service type and timeline to see its score band and how comparable projects fared](figures/screenshot.png)

## Why it matters
Most capacity that joins a US interconnection queue is never built. Investors, developers and lenders need to separate real projects from speculative ones before spending on diligence.

## Key findings
Generation projects that entered queues in 2005–2019, outcome as of the end of 2025:

- **21% were built** (3,285 of 15,638).
- **Location matters:** 45% of ERCOT projects were built, against 13% in CAISO.
- **Technology matters:** gas 31%, solar 16%, batteries 14%, offshore wind 4%.
- **Size cuts the odds:** 11% of projects of 500 MW or more were built, against 29% under 20 MW.
- **It takes years:** in five regions with dates, 14% were operating within 5 years and 22% within 10. Gas reached operation 3.2× as fast as solar.
- **The interconnection agreement is the key gate:** 56% of projects with a signed agreement were built.

![Share of projects built, by region and technology](figures/fig_base_rates.png)

## Model performance
Trained on 2005–2012 entries and tested on 7,452 projects that entered in 2015–2019, never shuffled across time.

| | Test AUC |
|---|---|
| Logistic regression (all inputs) | 0.64 |
| Gradient boosting (all inputs) | 0.66 |
| Screening tool model (region, technology, size, service, timeline) | 0.70 |

- The top tenth of scores were built 31.5% of the time, against 7.2% for the bottom tenth.
- Probabilities did not carry over to later cohorts (build rates fell from 28% to 19%), so the tool shows each score band's observed build rate instead of a model probability.

![Build rate by score decile, and calibration](figures/fig_model_test.png)

## Limitations
- The strongest input, the requested online date, can be revised after a project enters the queue, so its effect may be overstated. Without it, test AUC falls to 0.63.
- The public data has no costs, land, permitting, offtake or developer track record.
- Timing analysis covers CAISO, ERCOT, MISO, PJM and SPP only, where dates are recorded.
- The screening tool's simpler model was chosen after comparing input sets on the test data.

## Run it yourself
1. Download the data file `LBNL_Ix_Queue_Data_File_thru2025.xlsx` from [Berkeley Lab's Queued Up page](https://emp.lbl.gov/queues) and put it in this folder.
2. Install the packages: `pip install -r requirements.txt`
3. Run: `python queue_model.py`

It writes every result table and the screening tool's data to `outputs/` in about a minute.

## Methods
- **Projects:** generation interconnection requests entering 2005–2019 that are now operational (built) or withdrawn (not built).
- **Inputs known at entry:** region, grid operator, state, technology, hybrid flag, size, service type (NRIS/ERIS), entry year, requested years to online date.
- **Models:** logistic regression and gradient boosting (scikit-learn), with isotonic calibration; Aalen–Johansen cumulative incidence with withdrawal as a competing outcome; a cause-specific Cox model (lifelines).
- **Tests:** AUC with bootstrap intervals, lift by decile, calibration, permutation importance, input-set variants, and an 8-year sensitivity check.

## Data and credit
Lawrence Berkeley National Laboratory & GridTracker, *Queued Up: 2026 Edition* data file, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data is not included in this repository.

## Author
Chinweokem Richard Ahaneku · Mechanical engineer (BEng, University of Southampton; MSc Advanced Materials Science and Engineering, Imperial College London, in progress)
