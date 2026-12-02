# Data notice

The MIT licence in this repository applies to the source code written for these
projects. It does not grant rights to third-party datasets.

## Deutsche Bundesbank

`market_risk/market_data.xlsx` contains published yields of current German federal
securities from the Deutsche Bundesbank. The European System of Central Banks
permits free commercial and non-commercial reuse of publicly released statistics
when the source is quoted and the published statistics and metadata are not
modified.

Source: https://www.bundesbank.de/en/statistics/overview-of-the-statistical-series/-/3-yields-of-current-federal-securities-914558

Reuse terms: https://www.bundesbank.de/en/homepage/user-information/terms-of-use-regarding-the-reuse-of-escb-statistics-621188

## Go & Grow

The credit project uses the public Go & Grow loan dataset. The original workbook
and prepared `credit_data.xlsx` are excluded from Git. `credit_risk/prepare_data.py`
downloads the source when missing and prepares the notebook input locally.
Users remain responsible for complying with the publisher's current terms.

Dataset page: https://goandgrow.eu/en/public-statistics/

Direct workbook: https://sabanners001.blob.core.windows.net/statistics/public/loan_dataset_investor.xlsx

Go & Grow terms: https://goandgrow.eu/en/terms/

## Project 5 option quotes

See the [project README](SP500_hedge/README.md#run-the-notebook) for data preparation.
The script verifies the July–December 2022 sample archive and extracts two
observations of the same SPXW put for the worked example. It chooses
the strike nearest the August 25 index close among puts expiring September 16
with a positive bid and a non-crossed quote, then follows the contract on August 26.
The extract also includes the matching call quotes for put–call parity and
the two one-month Treasury yields from the sample manifest. The notebook cites
the published Yahoo Finance series used for the two ES closing observations.
The August 25 calibration and later backtest use European, PM-settled quotes
and Treasury yields interpolated from the sample manifest.

The backtest uses the August 25–31 pilot and the October 3–December 8 evaluation
window. Futures observations come from the `ES=F` column of the published
closing-price table. The September and December contract labels are assigned
from the 2022 roll schedule. Both windows stay within a single contract month.
The option observations are end-of-day quotes with approximate timing relative
to the futures marks. [ES closes](https://www.scribd.com/document/825780557/SP500-ESF)
· [Roll schedule](https://assets.ctfassets.net/8c2uto3zas3h/1QMXOGWfwsIGgLX31AWdNs/3b6d4aa8dbfce18b33e61b261488a096/Nadex_2022_Rollover_Schedule.pdf)

The generated files stay local. HistoricalData.net applies its redistribution
restrictions to free samples. [Dataset and field definitions](https://historicaldata.net/options.html)
and [data license, sections 1 and 3](https://historicaldata.net/terms.html).
