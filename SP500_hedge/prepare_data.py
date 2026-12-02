"""Prepare the local SPXW example from HistoricalData.net's free sample.

Run python prepare_data.py, or pass a previously downloaded sample ZIP as an argument.
Use --chain to also extract the August 25 chain for the Heston calibration.
Use --backtest to prepare the pilot and evaluation option chains as well.
Source and field definitions: https://historicaldata.net/options.html
Redistribution terms: https://historicaldata.net/terms.html
"""

import argparse
import hashlib
from html import unescape
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd


SAMPLE_URL = "https://historicaldata.net/file/options_sample_2022H2.zip"
SAMPLE_HASH = "8517b069f4d41e44f950dc79a3cdab694359b0fae91664190011e39dd8e48b76"
DAYS = ("2022-08-25", "2022-08-26")
EXPIRY = "2022-09-16"
OUTPUT = Path(__file__).resolve().parent / "data" / "spx_put_two_days.csv"
CHAIN_OUTPUT = OUTPUT.with_name("spxw_2022-08-25_chain.csv")
BACKTEST_OUTPUT = OUTPUT.with_name("spxw_backtest.csv.gz")
BACKTEST_WINDOWS = (("2022-08-25", "2022-08-31"), ("2022-10-03", "2022-12-08"))
ES_PAGE = "https://www.scribd.com/document/825780557/SP500-ESF"
ES_OUTPUT = OUTPUT.with_name("es_backtest_closes.csv")
COLUMNS = ["quote_date", "contract", "expiration", "strike", "bid", "ask",
           "underlying_close", "iv", "iv_flag", "delta"]


def check_archive(archive):
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != SAMPLE_HASH:
        raise ValueError("The downloaded archive differs from the documented sample.")


def read_two_day_quotes(source):
    observations = []
    rates = json.loads(source.read("day_by_date/manifest.json"))["rates"]
    for day in DAYS:
        with source.open(f"day_by_date/{day}_options.csv") as stream:
            chain = pd.read_csv(stream)
        quoted_options = chain.loc[
            chain["underlying"].eq("SPXW")
            & chain["expiration"].eq(EXPIRY) & chain["quote_date"].eq(day)
            & chain["bid"].gt(0) & chain["ask"].ge(chain["bid"])
        ]
        puts = quoted_options.loc[quoted_options["type"].eq("put")]
        if day == DAYS[0]:
            # Use only day-0 information. Break distance ties by lower strike.
            ranked = puts.assign(distance=(puts["strike"] - puts["underlying_close"]).abs())
            ranked = ranked.dropna(subset=["distance"]).sort_values(["distance", "strike", "contract"])
            if ranked.empty:
                raise ValueError(f"No eligible day-0 contract for {day}.")
            contract = ranked.iloc[0]["contract"]
        quote = puts.loc[puts["contract"].eq(contract), COLUMNS].copy()
        if len(quote) != 1:
            raise ValueError(f"Expected one two-sided quote for {contract} on {day}.")

        # Match the call to the put's strike, root and PM settlement.
        call_contract = contract[:10] + "C" + contract[11:]
        call = quoted_options.loc[quoted_options["contract"].eq(call_contract)]
        if len(call) != 1 or call.iloc[0]["settlement_time"] != "PM":
            raise ValueError(f"Expected one PM-settled call quote for {call_contract} on {day}.")
        quote["call_bid"] = call.iloc[0]["bid"]
        quote["call_ask"] = call.iloc[0]["ask"]
        quote["treasury_1m_rate"] = rates[day][0] / 100
        observations.append(quote)
    return pd.concat(observations, ignore_index=True)


def read_calibration_chain(source, day=DAYS[0]):
    columns = [
        "contract", "quote_date", "expiration", "strike", "type", "bid", "ask",
        "underlying_close",
    ]
    rates = json.loads(source.read("day_by_date/manifest.json"))["rates"][day]
    with source.open(f"day_by_date/{day}_options.csv") as stream:
        quotes = pd.read_csv(stream, usecols=columns + ["underlying", "style", "settlement_time"])
    chain = quotes.loc[
        quotes["underlying"].eq("SPXW") & quotes["style"].eq("E")
        & quotes["settlement_time"].eq("PM") & quotes["quote_date"].eq(day),
        columns,
    ].copy()
    tenors = np.array([1 / 12, 1 / 4, 1, 2, 5, 10, 30])
    yields = np.array(rates, dtype=float) / 100
    available = np.isfinite(yields)
    days_to_expiry = (pd.to_datetime(chain["expiration"]) - pd.Timestamp(day)).dt.days
    chain["rate"] = np.interp(days_to_expiry / 365, tenors[available], yields[available])
    return chain


def read_es_closes(page):
    text = unescape(page.read_text(encoding="utf-8"))
    if not re.search(r"Date\s+ES=F\s+\^GSPC", text):
        raise ValueError("Could not find the published ES=F closing price table.")
    rows = re.findall(
        r"(\d{1,2}/\d{1,2}/2022)\s+(\d+(?:\.\d+)?)\s+\d+(?:\.\d+)?", text,
    )
    prices = pd.DataFrame(rows, columns=["quote_date", "es_close"]).drop_duplicates()
    prices["quote_date"] = pd.to_datetime(prices["quote_date"], format="%m/%d/%Y")
    prices["es_close"] = prices["es_close"].astype(float)

    # Both windows are away from the roll dates in the 2022 Nadex schedule.
    windows = []
    for (start, end), contract in zip(BACKTEST_WINDOWS, ("ESU22", "ESZ22")):
        window = prices.loc[prices["quote_date"].between(start, end)].copy()
        window["es_contract"] = contract
        windows.append(window)
    selected = pd.concat(windows).sort_values("quote_date")
    if selected["quote_date"].duplicated().any() or selected.empty:
        raise ValueError("The published ES=F table has missing or conflicting observations.")
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, help="Optional local copy of the sample ZIP")
    parser.add_argument("--chain", action="store_true", help="Also prepare the Heston calibration chain")
    parser.add_argument("--backtest", action="store_true", help="Also prepare the backtest chains")
    parser.add_argument("--es-page", type=Path, help="Optional saved copy of the backtest ES=F source page")
    args = parser.parse_args()

    OUTPUT.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as temp:
        archive = args.archive
        if archive is None:
            archive = Path(temp) / "sample.zip"
            urlretrieve(SAMPLE_URL, archive)
        check_archive(archive)
        with ZipFile(archive) as source:
            quotes = read_two_day_quotes(source)
            if args.chain or args.backtest:
                chain = read_calibration_chain(source)
                staged_chain = Path(temp) / CHAIN_OUTPUT.name
                chain.to_csv(staged_chain, index=False, lineterminator="\n")
                staged_chain.replace(CHAIN_OUTPUT)
            if args.backtest:
                paths = source.namelist()
                days = sorted(
                    Path(name).name[:10] for name in paths if name.endswith("_options.csv")
                )
                days = [
                    day for day in days
                    if any(start <= day <= end for start, end in BACKTEST_WINDOWS)
                ]
                staged_backtest = Path(temp) / BACKTEST_OUTPUT.name
                with staged_backtest.open("wb") as stream:
                    all_chains = pd.concat(
                        [read_calibration_chain(source, day) for day in days], ignore_index=True,
                    )
                    all_chains.to_csv(stream, index=False, compression="gzip", lineterminator="\n")
                es_page = args.es_page
                if es_page is None:
                    es_page = Path(temp) / "es_page.html"
                    urlretrieve(ES_PAGE, es_page)
                es_prices = read_es_closes(es_page)
                if es_prices["quote_date"].dt.strftime("%Y-%m-%d").tolist() != days:
                    raise ValueError("ES=F closing dates do not match the selected option-chain dates.")
                staged_es = Path(temp) / ES_OUTPUT.name
                es_prices.to_csv(staged_es, index=False, lineterminator="\n", date_format="%Y-%m-%d")
                staged_backtest.replace(BACKTEST_OUTPUT)
                staged_es.replace(ES_OUTPUT)
        staged = Path(temp) / OUTPUT.name
        quotes.to_csv(staged, index=False, lineterminator="\n")
        staged.replace(OUTPUT)
    print(f"Saved {len(quotes)} observations to {OUTPUT}")
