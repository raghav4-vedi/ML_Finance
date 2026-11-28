"""Build the local two-day SPXW put example from HistoricalData.net's free sample.

Run python prepare_data.py, or pass a previously downloaded sample ZIP as an argument.
Source and field definitions: https://historicaldata.net/options.html
Redistribution terms: https://historicaldata.net/terms.html
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

import pandas as pd


SAMPLE_URL = "https://historicaldata.net/file/options_sample_2022H2.zip"
SAMPLE_HASH = "8517b069f4d41e44f950dc79a3cdab694359b0fae91664190011e39dd8e48b76"
DAYS = ("2022-08-25", "2022-08-26")
EXPIRY = "2022-09-16"
OUTPUT = Path(__file__).resolve().parent / "data" / "spx_put_two_days.csv"
COLUMNS = ["quote_date", "contract", "expiration", "strike", "bid", "ask",
           "underlying_close", "iv", "iv_flag", "delta"]


def extract_quotes(archive):
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != SAMPLE_HASH:
        raise ValueError("The downloaded archive differs from the documented sample.")

    observations = []
    with ZipFile(archive) as source:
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, help="Optional local copy of the sample ZIP")
    args = parser.parse_args()

    OUTPUT.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as temp:
        archive = args.archive
        if archive is None:
            archive = Path(temp) / "sample.zip"
            urlretrieve(SAMPLE_URL, archive)
        quotes = extract_quotes(archive)
        staged = Path(temp) / OUTPUT.name
        quotes.to_csv(staged, index=False, lineterminator="\n")
        staged.replace(OUTPUT)
    print(f"Saved {len(quotes)} observations to {OUTPUT}")
