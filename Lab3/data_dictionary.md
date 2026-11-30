# Data Dictionary — loan_default.csv

| column | type | description |
|---|---|---|
| loan_id | str | Unique loan identifier |
| age | int | Borrower age (years) |
| annual_income | int | Annual income (USD) |
| employment_length_years | float | Years employed |
| home_ownership | cat | RENT / MORTGAGE / OWN |
| loan_amount | int | Requested loan amount (USD) |
| loan_term_months | int | 36 or 60 |
| interest_rate | float | APR (%), inversely related to credit_score |
| loan_purpose | cat | Stated purpose of the loan |
| credit_score | int | 300–850 |
| debt_to_income | float | Debt-to-income ratio (%) |
| num_open_accounts | int | Open credit lines |
| num_delinquencies_2yr | int | Delinquencies in last 2 years |
| default | int | TARGET: 1 = defaulted, 0 = repaid |
