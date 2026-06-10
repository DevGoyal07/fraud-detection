# Data

The pipeline trains on a single transaction table with one row per transaction:

| column            | description                                  |
|-------------------|----------------------------------------------|
| transaction_id    | unique id                                    |
| card_id           | entity the velocity features are grouped by  |
| timestamp         | transaction time (parseable datetime)        |
| amount            | transaction amount                           |
| merchant_category | categorical                                  |
| device_type       | categorical                                  |
| country           | categorical (US = home)                      |
| is_fraud          | label (0/1)                                  |

## Default: synthetic data
`python3 -m src.generate_data` writes `data/transactions.csv`. Fraud is injected as
realistic *bursts* on compromised cards (rapid, often higher-value, new-device / foreign
transactions), so velocity and deviation-from-history features carry real signal.

## Using the real IEEE-CIS Fraud Detection dataset
1. Download from Kaggle (requires accepting the competition rules):
   ```bash
   kaggle competitions download -c ieee-fraud-detection
   ```
2. Unzip `train_transaction.csv` and `train_identity.csv` into `data/ieee/`.
3. Build `data/transactions.csv` in the pipeline schema:
   ```bash
   python3 -m src.load_ieee
   ```
4. Train exactly as before — no other changes:
   ```bash
   python3 -m src.train
   ```

`src/load_ieee.py` performs the column mapping below. Only the *train* files are used
(the Kaggle test files are unlabeled); the pipeline makes its own out-of-time split.

- `isFraud` -> `is_fraud`
- `TransactionDT` -> `timestamp` (seconds added to a 2017-12-01 reference)
- `TransactionAmt` -> `amount`
- `card1/2/3/5` + `addr1` -> `card_id` (composite proxy for a card/account)
- `ProductCD` -> `merchant_category`
- `DeviceType` (identity) -> `device_type`
- `addr2` -> `country` (modal region = home `US`; others `C<code>`; missing = home)

The feature engineering and serving code are dataset-agnostic; only this loader changes.

**Rich features:** `load_ieee` automatically passes through IEEE-CIS's strongest raw
predictors when present — the `C1–C14` counting features, `D1–D15` time-deltas, `M1–M9`
match flags, `dist1`, card network/type (`card4`/`card6`) and email domains — on top of the
engineered velocity/deviation features. The model uses whatever columns exist, so the same
`python3 -m src.train` works on both synthetic (18 features) and real IEEE-CIS (~65 features).
