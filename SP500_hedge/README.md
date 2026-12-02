# Hedging S&P 500 index puts with futures

The study compares Black-76 and Heston hedges for short SPXW puts. It measures how model choice and small changes to calibration quotes affect the number of E-mini S&P 500 futures contracts sold and the next day's P&L.

[Notebook](spx_hedge_calibration.ipynb) · [Report](Latex/spx_hedge_report.pdf) · [LaTeX source](Latex/spx_hedge_report.tex)

## Run the notebook

From the repository root, install the dependencies, prepare the data and open the notebook.

```bash
python -m pip install -r requirements.txt
python SP500_hedge/prepare_data.py --backtest
jupyter notebook SP500_hedge/spx_hedge_calibration.ipynb
```

Run the cells in order. The last section runs 940 Heston refits.

The preparation script checks the option sample archive against its published checksum and saves the quote files locally. If you have already saved the options ZIP and the ES closing-price page, pass those files directly.

```bash
python SP500_hedge/prepare_data.py /path/to/options_sample_2022H2.zip --backtest --es-page /path/to/es_page.html
```

See the [data notice](../DATA_NOTICE.md#project-5-option-quotes) for the sources and redistribution terms.

## Build the report

From the repository root, run the following with a LaTeX installation that includes latexmk.

```bash
cd SP500_hedge/Latex
latexmk -pdf spx_hedge_report.tex
```
