# Fashion Store Data Generator

Synthetic fashion-store data built from trend research. The project turns trend cycles into product posts, search queries, and day-wise demand signals.

![Fashion store data pipeline](pipeline.svg)

## Outputs

| Path | What it contains |
| --- | --- |
| `data/trend.json` | Date-wise trend demand values. |
| `data/posts/` | Generated post JSON for each fashion concept. |
| `genration/demand/demand_results.json` | Query-to-product match results with scores. |
| `genration/trend/trend_cycles_2026.csv` | Trend start, peak, end, and cycle metadata. |
| `genration/demand/demand.npz` | Generated product x date demand matrix when the demand script is run. |
| `genration/demand/demand_modified_preview.xlsx` | Small spreadsheet preview of the demand matrix. |

## Pipeline

1. Start with deep-research fashion trends.
2. Convert each trend into high-level concepts based on season and active date range.
3. Generate up to 10 posts per concept using indirect real-world signals.
4. Generate queries from trends, search them across the dataset, and aggregate matches.
5. Build demand curves from the aggregated signal using a normal distribution around the trend start date.

## Matching

Each generated query is embedded with Gemini and compared against product vectors using dot product search:

```text
match_score = product_vector · query_vector
```

Scores from all queries for the same trend are summed per product. Negative totals are clipped to `0`, so only positive semantic matches can create demand.

Example matched product image from the output data:

<img src="https://cdn.shopify.com/s/files/1/0776/0419/2550/files/23FEW18770-120815_1.jpg?v=1721304922" alt="Example matched fashion product" width="220" />

## Demand Table

The demand generator writes one matrix where rows are products and columns are dates.

![Max-normalized demand lines](genration/demand/plots/08_all_products_max_100_lines.png)

| Array | Shape | Meaning |
| --- | --- | --- |
| `ids` | `(N,)` | Product IDs aligned with demand rows. |
| `gender` | `(N,)` | Product gender segment for each row. |
| `dates` | `(T,)` | Timeline aligned with demand columns. |
| `demand` | `(N, T)` | Final demand value for each product on each date. |

Preview from `genration/demand/demand_modified_preview.xlsx`:

| product_id | gender | 12-29-2025 | 12-30-2025 | 12-31-2025 | 1-1-2026 | 1-2-2026 | 1-3-2026 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `0009f8a31c9ee0912bf0ba2be0dc9474` | female | 18.18 | 18.18 | 18.19 | 20.29 | 21.96 | 24.41 |
| `000fb8e2f6e1df0b0123728bc4271570` | female | 18.18 | 18.18 | 18.19 | 20.76 | 22.74 | 25.76 |
| `00195669dca9456a8ef7750c2536ee06` | female | 18.18 | 18.18 | 18.19 | 20.36 | 22.02 | 24.44 |
| `00307a15185b481d4557c97f596fedc6` | female | 18.18 | 18.18 | 18.19 | 20.39 | 22.08 | 24.59 |

The preview has 11 rows and 360 columns: 2 identity columns plus one column per date.

For a trend on date `d`, the product contribution is:

```text
demand_contribution(product, d) = trend_value(d) * (product_score / top_score) ^ 2
final_demand = base_demand + sum(all trend contributions)
```

The square makes strong matches matter more while keeping weak matches small. The default `base_demand` is `20`, so every product has minimum background demand.

## Trend Cycles

Trend-cycle values are generated with a normal curve:

```text
trend_value(day) = peak_height * exp(-0.5 * ((day - peak_day) / sigma) ^ 2)
sigma = cycle_length / 6
```

This keeps most demand inside the start-to-end window, peaks on `Trend_Peak_Date`, and fades naturally on both sides.

Current distribution in `genration/trend/trend_cycles_2026.csv`:

| Type | Count | Share | Avg cycle | Avg peak | Why it behaves this way |
| --- | ---: | ---: | ---: | ---: | --- |
| `Festive` | 140 | 41.2% | 9.8 days | 83.7 | Short, high-intensity event windows around holidays and cultural moments. |
| `Random` | 100 | 29.4% | 51.0 days | 57.3 | General style trends can start any time and usually build more slowly. |
| `Seasonal` | 100 | 29.4% | 54.3 days | 69.6 | Weather and season-driven demand lasts longer than festival spikes. |

The current CSV contains 3 populated types. No fourth trend type is present in the generated file.

## Match Result Fields

| Field | Meaning |
| --- | --- |
| `query` | Generated search phrase for a trend. |
| `gender` | Corpus searched for that query. |
| `score` | Dot product similarity score. Higher is a stronger match. |
| `id`, `title`, `brand` | Matched product identity. |
| `product_category` | Product category used for analysis. |
| `price`, `sale_price` | Product pricing fields from the source data. |
| `link`, `image_link` | Product URL and image URL. |

## Scripts

- `genration/trend/`: trend timeline and summary generation.
- `genration/post/`: post and query generation.
- `genration/demand/`: embeddings, demand generation, and demand analysis.

The generated data is mock data, designed for testing fashion discovery, ranking, and demand-modeling workflows.