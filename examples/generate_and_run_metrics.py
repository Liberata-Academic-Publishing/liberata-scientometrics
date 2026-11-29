"""
In this example, we generate synthetic data with the generating functions and run metrics
"""

from liberata_metrics.generators import generate_references_matrix, generate_shares_matrix, build_capital_matrix

from liberata_metrics.metrics.portfolio_metrics import (
    academic_capital,
    allocation_weights,
    portfolio_hhi,
    portfolio_gini,
    portfolio_normalized_entropy,
    get_per_manuscript_cap,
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

#Finall, build a capital matrix!
capital = build_capital_matrix(references, shares)

#Visualize the shapes
print(f"References matrix shape : {references.shape}")
print(f"Shares matrix shape     : {shares.shape}")
print(f"Capital matrix shape    : {capital.shape}")


#Run some metrics!
total_cap = academic_capital(capital, contributor_index_map)
weights   = allocation_weights(capital, contributor_index_map)
hhi       = portfolio_hhi(capital, contributor_index_map)
gini      = portfolio_gini(capital, contributor_index_map)
entropy   = portfolio_normalized_entropy(capital, contributor_index_map)

print("Portfolio metrics")
print(f"Academic capital: {total_cap}")
print(f"HHI: {hhi:.4f}")
print(f"Gini coefficient: {gini:.4f}")
print(f"Normalized entropy: {entropy:.4f}")



#Now let's change our map to check out only the first contributor
first_contributor = contributor_ids[0]
single_map = {first_contributor: contributor_index_map[first_contributor]}

single_cap     = academic_capital(capital, single_map)
single_weights = allocation_weights(capital, single_map)
single_hhi     = portfolio_hhi(capital, single_map)
single_gini    = portfolio_gini(capital, single_map)
single_entropy = portfolio_normalized_entropy(capital, single_map)

print(f"Portfolio metrics for contributor {first_contributor}")
print(f"Academic capital: {single_cap:.4f}")
print(f"HHI: {single_hhi:.4f}")
print(f"Gini coefficient: {single_gini:.4f}")
print(f"Normalized entropy: {single_entropy:.4f}")