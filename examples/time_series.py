"""
In this example, we generate synthetic data with the generating functions and run time series metrics
"""

from datetime import timedelta

from liberata_metrics.generators import (
    generate_references_matrix,
    generate_shares_matrix,
    generate_capital_time_series,
)

from liberata_metrics.metrics.portfolio_metrics import (
    get_returns,
    get_expected_returns,
    get_volatility,
    get_sharpe_ratio,
    get_arc,
)


#Use the function to generate reference data!
references, manuscript_ids, manuscript_index_map, upload_dates, manuscript_meta_df, \
    primary_memberships, all_memberships, topic_index_map = generate_references_matrix(
        num_manuscripts=50,
        citation_density=0.08,
        seed=42,
    )

#Now we generate a shares matrix!
shares, contributor_ids, contributor_index_map = generate_shares_matrix(
    manuscript_ids=manuscript_ids,
    manuscript_index_map=manuscript_index_map,
    num_contributors=10,
    avg_contributors_per_man=3,
    std_contributors_per_man=1,
    contributor_shares_dist="dirichlet",
    seed=42,
)


#Build capital snapshots across time using temporal ordering of uploads
start_date = min(upload_dates.values())
end_date   = max(upload_dates.values())

timeseries = generate_capital_time_series(
    references=references,
    shares=shares,
    manuscript_index_map=manuscript_index_map,
    upload_dates=upload_dates,
    start_date=start_date,
    end_date=end_date,
    time_step=timedelta(days=90),
)

#Drop snapshots from before any manuscripts were published so returns are well-defined
populated = [(t, s) for t, s in zip(timeseries['timestamps'], timeseries['capital_snapshots']) if s.nnz > 0]
timestamps = [t for t, _ in populated]
snapshots  = [s for _, s in populated]

print(f"Time steps     : {len(snapshots)}")
print(f"First snapshot : {timestamps[0]}")
print(f"Last snapshot  : {timestamps[-1]}")
print(f"Snapshot shape : {snapshots[-1].shape}")


#Use all contributors as the portfolio subset
portfolio_subset = contributor_index_map

#Time the snapshots as days elapsed since the start for expected-returns calculation
time_history = [float((t - timestamps[0]).days + 1) for t in timestamps]


#Run time series metrics!
returns_simple   = get_returns(snapshots[0], snapshots[-1], portfolio_subset)
returns_expected = get_expected_returns(snapshots, time_history, portfolio_subset)
volatility, _    = get_volatility(snapshots, portfolio_subset)
sharpe           = get_sharpe_ratio(snapshots, portfolio_subset)
arc              = get_arc(snapshots, portfolio_subset)

print("Time series metrics")
print(f"Simple returns (start -> end) : {returns_simple:.6f}")
print(f"Expected returns (per day)    : {returns_expected:.6f}")
print(f"Volatility (std of returns)   : {volatility:.6f}")
print(f"Sharpe ratio                  : {sharpe:.4f}")
print(f"ARC (returns-to-capital)      : {arc:.6f}")
