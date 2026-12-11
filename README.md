# Funding Structure and Service Quality: Fintech Lenders, Banks, and Monetary Policy Shocks

FIN 611 final paper code (William Mitchell, NJIT). Tests whether consumer-complaint
outcomes at fintech lenders respond differently than at banks to Federal Reserve
target-rate changes, using the CFPB Consumer Complaint Database.

## Contents
- `fomc_complaints_did.py` : the full pipeline (classification, panel, all models, tables, figures)
- `data/complaints_filtered.csv.gz` : complaints matched to the 28 firms (lending/payment products)
- `data/firm_month_panel.csv` : firm-month analysis panel
- `results/` : every table (CSV) and figure (PNG) reported in the paper

## Reproduce (Google Colab)
1. Download the full CSV from https://www.consumerfinance.gov/data-research/consumer-complaints/
   (the paper uses the file downloaded November 3, 2026).
2. Upload `fomc_complaints_did.py` and `complaints.csv.zip` to Colab.
3. Run: `!python fomc_complaints_did.py --cfpb complaints.csv.zip --outdir results --reps 999`
   Optional market-rate check: add `--dgs2 DGS2.csv` (FRED series DGS2).

Python 3.9+, packages in `requirements.txt` (no statsmodels needed).

## Notes
- The FOMC decision list (23 changes, Jul 2019 to Sep 2026) is in the script and in `results/appendix_fomc_events.csv`.
- The final, incomplete month of the CFPB file is dropped automatically.
- Data source: Consumer Financial Protection Bureau, Consumer Complaint Database (public).
