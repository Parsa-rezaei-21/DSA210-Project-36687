# Personal Habits DSA Project

## Research question
Are daily Tar practice and Arabic study durations associated with daily Quran recitation duration, or does Quran recitation appear statistically independent of them?

## Files
- `main.py`: analysis program and selected DSA implementations.
- `activities.csv`: the 81 daily observations supplied for the project.
- `outputs/`: generated statistics, processed data, and charts (created after running).

## Setup
Install Python 3.10+ and run:

```bash
py -m pip install pandas numpy scipy matplotlib
```

## Run
Keep `main.py` and `activities.csv` in the same folder, then run:

```bash
py main.py
```

## Analyses
- Descriptive statistics
- Pearson and Spearman correlations
- Multiple linear regression (NumPy least squares)
- Lagged correlations (0–7 days)
- First-difference correlations
- 7-day moving averages
- Daily trend, correlation, scatter, change, and lag plots

## DSA implementations
- Merge sort: O(n log n)
- Binary search: O(log n), on sorted dates
- Sliding-window average: O(n)

## Important interpretation limits
Association does not imply causation. A non-significant result does not prove independence. Time trends, autocorrelation, small sample size, and multiple lag tests limit conclusions. Confirm that missing dates really represent missing observations; use zero only for confirmed zero-activity days.
