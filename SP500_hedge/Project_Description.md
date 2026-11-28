# 5th Project (This one, slightly more deeper and advanced than the 4 before

As I explore stochatsic calclus and develop my finance background much deeper, I will structure a financial problem an dtry to solve it here using the tools I am learning. This will involve machine learning tools as well- primarily regression. 

## How sensitive is an SPX futures hedge to Heston calibration?

For a fixed short position in S&P 500 index puts, how much does the futures hedge change across Heston calibrations that fit the same option market equally well? Does that difference matter for next-day hedging losses after trading costs?

### Study design

1. **Explain one hedge.** Start with one put over two trading days. Derive the Heston minimum-variance hedge using Itô’s lemma and compare it with a Black–Scholes delta computed at the put’s implied volatility. Convert both hedge ratios to futures contracts using the contract multipliers. Reconcile the option P&L, futures P&L and trading costs by hand.
2. **Measure uncertainty in the trade.** Fit Heston to an option chain, vary the input prices within their bid–ask spreads, and refit. Judge each fit on the same held-out strikes using errors measured relative to the quoted spreads. For fits of comparable quality, report the range of hedge sizes for a fixed position and whether they imply different trades after contract rounding.
3. **Measure the consequence in dollars.** Once timestamp-aligned option and futures histories are available, set each hedge using information available at the decision time. Compare Heston and Black–Scholes on the same contracts and dates. Measure average daily downside loss as the mean of `max(−net hedged P&L, 0)` over all test days. Report turnover and costs alongside it so the reader can see what drove the difference.

### Deliverable

A reproducible report for a specified position and date should show the benchmark hedge, the range across plausible Heston fits and a worked P&L reconciliation. Over a date range, the report should lead with how often calibration changed the executable trade and how much that mattered in dollars.

**First milestone:** complete the two-day reconciliation and measure hedge dispersion on one real option chain. The historical comparison requires a separate check of quote timing and futures coverage.
