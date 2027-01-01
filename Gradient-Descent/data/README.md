# German Credit (10-column version)

`german_credit.csv`: 1,000 real consumer loans from a bank in southern Germany, granted between 1973 and 1975, one row per borrower. `Risk` is `good` (700, repaid) or `bad` (300, defaulted). The 1,000 loans are a stratified sample in which bad loans were heavily over-sampled: 30% bad here, against about 5% in the bank's real book (Grömping 2019). So the predicted chances of default, and the prices built on them, are too high for a real applicant; a lender would correct them for the true rate before use.

| Column | Meaning |
|---|---|
| Age | years |
| Sex | derived from a combined sex and marital-status code; see the warning below |
| Job | 0 unskilled non-resident, 1 unskilled resident, 2 skilled, 3 highly skilled |
| Housing | own, rent, free |
| Saving accounts | little, moderate, quite rich, rich; empty = no savings account or unknown |
| Checking account | little, moderate, rich (a category, not an amount); empty = no checking account |
| Credit amount | loan amount in Deutsche Mark (DM) |
| Duration | months |
| Purpose | car, furniture/equipment, radio/TV, education, business, ... |
| Risk | good or bad |

Known problems, so you can mention them in your memo:
- The widely used 1994 Statlog file has coding errors (Grömping 2019). A corrected version, South German Credit, is on UCI.
- The original data has no separate sex variable, only a combined sex and marital-status code; the `Sex` column here was derived from it and cannot be fully trusted. The lab drops it, which a lender would also have to do.
- 1,000 loans from the 1970s: the numbers show the method, not today's risk.

Source: Hofmann, H. (1994). Statlog (German Credit Data). UCI Machine Learning Repository, https://doi.org/10.24432/C5NC77 (CC BY 4.0). Corrections: Grömping, U. (2019). South German Credit Data: Correcting a Widely Used Data Set. Report 4/2019, Beuth University of Applied Sciences Berlin; UCI dataset 522. This 10-column selection (the Kaggle "German Credit Risk" layout) was taken from the Hugging Face dataset `AiresPucrs/german-credit-data` (CC0 1.0). The Day 3 assignment uses the full 20-column version from OpenML.
