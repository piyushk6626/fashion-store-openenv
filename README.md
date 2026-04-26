# Fashion Store: Can an AI Run a Real Shop?

Managing an offline fashion store is not one problem. It is a hundred small bets made before the customer walks in.

What should the store buy? Which products deserve the front display? Should prices go up for high-demand pieces, or down before stock gets stuck? Is this spike because Diwali is coming, because winter is obvious, or because some unpredictable pattern like polka dots quietly started moving through social media?

This project turns that messy retail instinct into a long-horizon AI environment.

## The World Starts With Trends

Fashion is partly predictable. Seasons come back. Festivals arrive on the calendar. A cold week pushes jackets. A wedding period lifts ethnic wear.

But the interesting part is the trend that is not written on the calendar. A color, silhouette, print, or micro-style can suddenly matter. To model that, the data generator builds synthetic demand from research-backed trend cycles, product matches, social signals, and date-wise demand curves.

<p align="center">
  <img src="image/08_all_products_max_100_lines.png" alt="Max-normalized product demand lines across 2026" width="780" />
</p>

Each line is a product trying to live through the year. Some peaks are clean and obvious. Others are noisy, late, short, or surprising. That is the point: a useful agent cannot just memorize a calendar. It has to read the room.

Trend and demand generation live here: [fashion_store_data_generator](https://github.com/piyushk6626/fashion_store_data_generator).

## The Store Becomes a Game You Can Lose

The environment is a 90-day Indian fashion retail simulation. Every 3 simulated days, the agent receives the current store state and must commit to one bundle of business decisions.

It can:

- Search suppliers with `buying_search`.
- Read recent social posts with `social_media`.
- Keep strategy memory with `edit_notes`.
- Order inventory, update prices, move items between folded, hanger, and display space, and activate store actions like campaigns, delivery, stylists, or faster billing.

The store starts with cash, 500 SKUs, limited display capacity, customer satisfaction, pending orders, demand scores, and daily operating costs. A decision is not judged instantly. The environment advances the shop, sells products, receives inventory, charges recurring costs, updates satisfaction, and scores the agent by profit relative to starting capital.

That makes the task feel less like answering a question and more like running a business. Over-order and cash dies. Under-order and demand is wasted. Discount too hard and margin disappears. Chase short-term profit and customer satisfaction can fall apart.

The environment and supplier harness live here: [fashion-mcp](https://github.com/piyushk6626/fashion-mcp).

## Then We Train for the Long Run

The training setup asks a simple question: can a model stay good for the whole season?

First, supervised traces teach the model the shape of the job: read observations, call tools, reason about stock, and emit valid JSON actions. Then long-horizon rollouts test whether the strategy survives 30 decision windows across 90 simulated days.

<p align="center">
  <img src="image/avg_environment_reward_by_step.svg" alt="Average environment reward by step" width="32%" />
  <img src="image/avg_bank_balance_by_step.svg" alt="Average bank balance by step" width="32%" />
  <img src="image/avg_inventory_value_by_step.svg" alt="Average inventory value by step" width="32%" />
</p>

The important signal is balance. A strong run grows sales capacity, keeps cash healthy, avoids inventory traps, and maintains enough customer satisfaction for the next decision to still matter.

In the reported training runs, the long-horizon variant improves mean ending profit from about 555k to 775k while keeping the best final-step average reward among the trained models.

Training details live here: [superlong_horizon_training](https://github.com/piyushk6626/superlong_horizon_training).

## Why This Matters

Most AI benchmarks reward the next answer. Retail rewards the next month.

This environment is built for that harder question: can an agent notice demand before it peaks, buy early enough to matter, price without killing conversion, spend money without starving cash, and keep making sane choices after the easy first move is gone?

That is the story of this Fashion Store OpenEnv: not a chatbot shopping demo, but a small simulated business where every action becomes tomorrow's constraint.
