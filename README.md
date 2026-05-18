# Fashion Store OpenEnv

Can an AI run a real shop for a whole season?

This project is a 90-day Indian fashion retail simulation built for long-horizon
agent training. The agent is not answering a single shopping question. It is
running a store: reading trends, buying inventory, setting prices, arranging
display space, launching store actions, and living with the consequences three
days at a time.

<p align="center">
  <img src="image/assets/1.png" alt="Fashion Store OpenEnv hero showing an AI store manager inside a fashion shop" width="980" />
</p>

The central question is simple:

> Can a model make decisions that still look smart after the store has moved
> forward, money has been spent, products have sold, customers have reacted,
> and tomorrow's constraints have changed?

## The Story

Every fashion store begins before the customer arrives.

Some demand is obvious. Winter lifts jackets. Festival dates move ethnic wear.
Wedding season changes what people buy. But the harder demand is quieter: a
print starts appearing in social posts, a color gets saved more often, a
silhouette moves faster than expected, and the store has to react before the
peak is gone.

<p align="center">
  <img src="image/assets/8.png" alt="Fashion demand trend story across 2026" width="980" />
</p>

This environment turns that retail instinct into a measurable agent task. The
agent sees only the current state and a few tools. It must decide what to buy,
what to discount, what to move to display, and when to spend on campaigns or
operations.

## How The Dataset Is Generated

The data starts with fashion trend research, then becomes synthetic demand that
the environment can simulate day by day.

<p align="center">
  <img src="image/assets/datasetgenration/1.png" alt="From trend research to synthetic fashion demand" width="780" />
</p>

Trend cycles are mapped onto a 2026 calendar. Some are short and sharp, like
festival spikes. Some last longer, like seasonal winter or monsoon demand. Some
are random micro-trends, because fashion does not always wait for the calendar.

<p align="center">
  <img src="image/assets/datasetgenration/2.png" alt="Generated posts and queries matched to product embeddings" width="780" />
</p>

For each fashion concept, the generator creates social-style posts and search
queries. Those queries are embedded and matched against product embeddings with
dot-product similarity. Strong semantic matches get more demand contribution;
weak matches stay small.

<p align="center">
  <img src="image/assets/datasetgenration/3.png" alt="Every product receives day-wise demand signals" width="780" />
</p>

Each product receives a day-wise demand signal made from four layers:

- Base demand, so every product has some background movement.
- Festival spikes, short high-intensity windows around events.
- Seasonal demand, longer curves around weather and recurring periods.
- Random micro-trends, noisy bursts that test whether the agent can adapt.

<p align="center">
  <img src="image/assets/datasetgenration/4.png" alt="Fashion Store data generator pipeline" width="780" />
</p>

The final output is a product-by-date demand matrix. In this repo, that matrix
is bundled as `data/demand.npz`, with aligned seed CSVs under `data/` and
episode snapshots under `data/episodes/`.

The data generation project lives here:
[fashion_store_data_generator](https://github.com/piyushk6626/fashion_store_data_generator).

## The Environment

The simulator exposes a store through OpenEnv. Every step is one decision
window: the agent observes the store, optionally calls tools, and then commits
one bundled action. The environment advances by 3 simulated days.

<p align="center">
  <img src="image/assets/2.png" alt="The environment observation available to the agent" width="980" />
</p>

The observation includes:

- Store snapshot: day, date, bank balance, satisfaction, sales capacity, active actions.
- Stock state: product, gender, buying price, selling price, location, quantity, stock value.
- Pending orders: supplier orders that have not arrived yet.
- Store actions: campaigns and operations the agent can activate.
- Social feed: recent posts that hint at demand shifts.
- Latest buying search results: supplier candidates from the last search.
- Notes: strategy memory the agent can create and update.

The environment starts with 500 SKUs, limited display/hanger/folded capacity, a
fixed starting bank balance, demand scores, daily costs, customer satisfaction,
and an episode horizon of 90 days.

## The Tools

The agent is allowed to gather context before committing the next action.

<p align="center">
  <img src="image/assets/3.png" alt="The tools available to the AI store manager" width="980" />
</p>

Tool calls do not advance time. They help the model prepare:

- `buying_search`: find supplier products and prices before ordering.
- `social_media`: inspect recent trend signals and customer buzz.
- `edit_notes`: maintain strategy memory across the episode.

When the agent is ready, it emits one JSON action bundle with orders, price
updates, merchandising moves, store-action activations, and note edits.

## One Decision Window

A full run is 30 decision windows across a 90-day season.

<p align="center">
  <img src="image/assets/5.png" alt="One decision window in the 90-day simulation" width="980" />
</p>

One step works like this:

1. Observe the store state.
2. Use tools if more context is needed.
3. Commit one bundled decision.
4. Simulate the next 3 days.
5. Receive reward, updated state, and business metrics.

The live store always moves forward by 3 days. Reward is computed with a
separate 6-day forward simulation, so the model is pushed to think beyond the
immediate next day.

## Business Physics

The simulation is intentionally unforgiving. Every choice creates a trade-off.

<p align="center">
  <img src="image/assets/6.png" alt="Business physics for pricing and inventory trade-offs" width="980" />
</p>

Over-ordering protects availability but traps cash. Under-ordering preserves
cash but loses demand. Pricing too high protects margin but hurts conversion.
Pricing too low moves units but can erase profit.

<p align="center">
  <img src="image/assets/7.png" alt="Business physics for merchandising operations and customer satisfaction" width="980" />
</p>

Display placement, campaigns, stylists, delivery, and faster billing can lift
sales capacity or demand, but they cost money. Customer satisfaction matters
because bad decisions do not only hurt today's sale. They weaken the future.

## Reward

The environment rewards sustained business performance, not isolated good
answers.

<p align="center">
  <img src="image/assets/4.png" alt="How reward works in the Fashion Store environment" width="980" />
</p>

Reward is driven by profit relative to starting capital, with the store physics
making profit depend on revenue, cost of goods, recurring operating costs,
inventory health, pricing, capacity, and customer satisfaction.

That is why the best strategy is balance. A model has to buy early enough to
catch demand, avoid stockouts, avoid inventory traps, preserve cash, and keep
customers happy long enough for the next decision to matter.

## Training The Agent

The training path asks whether the strategy survives the whole season.

<p align="center">
  <img src="image/assets/9.png" alt="Training the agent from supervised traces to long-horizon rollouts" width="980" />
</p>

The workflow is:

1. Generate or load episode seeds from the synthetic retail world.
2. Collect supervised traces where a stronger model plays the environment.
3. Use SFT to teach the format: observe, call tools, reason, and emit valid actions.
4. Run long-horizon rollouts across 30 decision windows.
5. Compare models using reward, bank balance, inventory value, satisfaction, and profit.

The reported training setup uses Tinker for SFT warmup and long-horizon RL
experiments. PyTorch enters through the training stack and Tinker cookbook
dependencies. Unsloth is part of the broader open-model fine-tuning workflow for
efficient SFT experiments, while this repo stays focused on the OpenEnv
environment, data, runner, and evaluation scripts.

Training details live here:
[superlong_horizon_training](https://github.com/piyushk6626/superlong_horizon_training).

## What The Curves Say

The project keeps the current result images because they show the thing that
matters: whether performance holds over time.

<p align="center">
  <img src="image/avg_environment_reward_by_step.svg" alt="Average environment reward by step" width="32%" />
  <img src="image/avg_bank_balance_by_step.svg" alt="Average bank balance by step" width="32%" />
  <img src="image/avg_inventory_value_by_step.svg" alt="Average inventory value by step" width="32%" />
</p>

In the reported runs, the long-horizon trained variant improves mean ending
profit from about 555k to 775k while keeping the strongest final-step average
reward among the trained models. The useful signal is not one lucky decision.
It is whether cash, inventory, and reward stay healthy across the full horizon.

The raw product-demand plot is also kept because it shows why the environment is
hard: different products peak at different times, and many curves are noisy.

<p align="center">
  <img src="image/08_all_products_max_100_lines.png" alt="Max-normalized product demand lines across 2026" width="780" />
</p>

## Tech Stack

| Layer | What it is used for |
| --- | --- |
| OpenEnv | Environment contract, typed observations/actions, HTTP client/server runtime. |
| FastAPI | Serves the OpenEnv app on port `8000`. |
| Pydantic | Defines store observations, actions, tool inputs, and tool outputs. |
| NumPy | Loads and serves the product-by-date demand matrix in `data/demand.npz`. |
| PyTorch | Used by the training ecosystem through the Tinker cookbook stack. |
| Tinker | SFT warmup, checkpointed open-model sampling, and long-horizon RL runs. |
| Unsloth | Efficient open-model fine-tuning path used around the SFT workflow. |
| OpenAI-compatible clients | Drive GPT and Tinker-hosted model comparisons through the runner scripts. |
| Docker | Deploys the environment as an OpenEnv-compatible service. |

## Repository Map

```text
fashionStoreEnv/
|-- server/
|   |-- app.py                         # OpenEnv/FastAPI app
|   |-- fashionStoreEnv_environment.py # simulator and reward physics
|   `-- buying_search.py               # supplier search adapter and local fallback
|-- models.py                          # Pydantic action/observation/tool models
|-- client.py                          # OpenEnv HTTP client wrapper
|-- infranse.py                        # reference LLM runner
|-- infrence2.py                       # trace-heavy inference runner
|-- scripts/
|   |-- collect_sft_traces.py          # collect tool-calling SFT traces
|   |-- launch_rl_runs.py              # launch Tinker/GRPO runs
|   |-- run_365_day_model_compare.py   # compare SFT GPT-OSS and GPT models
|   `-- generate_seed_data.py          # rebuild seed CSVs from demand data
|-- data/
|   |-- demand.npz                     # product x date demand matrix
|   |-- stock.csv                      # initial stock
|   |-- store_state.csv                # initial store state
|   `-- episodes/                      # dated episode seeds
|-- social_media/                      # daily synthetic social posts
|-- image/                             # charts and README story assets
|-- openenv.yaml                       # OpenEnv runtime spec
|-- pyproject.toml                     # package metadata and dependencies
`-- Dockerfile                         # OpenEnv deployment image
```

## Run Locally

Install and start the environment:

```bash
uv sync --extra dev
uv run server
```

Run the reference LLM client against the local OpenEnv server:

```bash
export OPENAI_API_KEY=...
export ENV_URL=http://localhost:8000
uv run --with openai --with python-dotenv python -m fashionStoreEnv.infranse
```

Run tests:

```bash
uv run pytest
```

Minimal in-process usage:

```python
from fashionStoreEnv.server.fashionStoreEnv_environment import FashionstoreenvEnvironment
from fashionStoreEnv.models import FashionstoreenvAction, OrderRequest

env = FashionstoreenvEnvironment()
obs = env.reset()

results = env.buying_search(query="oversized wool coat", gender="female", limit=5)
obs = env.step(FashionstoreenvAction(orders=[
    OrderRequest(product=results[0].product_name, gender="female", quantity=4)
]))
```

## Related Projects

- Data generation: [fashion_store_data_generator](https://github.com/piyushk6626/fashion_store_data_generator)
- Supplier/search harness: [fashion-mcp](https://github.com/piyushk6626/fashion-mcp)
- Long-horizon training: [superlong_horizon_training](https://github.com/piyushk6626/superlong_horizon_training)

## Why This Exists

Most AI benchmarks reward the next answer. Retail rewards the next month.

Fashion Store OpenEnv is a small simulated business where every action becomes
tomorrow's constraint. The agent has to read the room, spend carefully, stock
ahead of demand, price without breaking conversion, and keep doing that after
the easy first move is gone.
