# Superlong Horizon Training

A compact training and evaluation report for the Fashion Store long-horizon agent. The goal is simple: teach a model to run a store across a full simulated season, then explain the results through the generated graphs.

## What This Project Does

The agent manages a fashion store for **90 simulated days**. One full episode has **30 decision windows**, and each window advances the store by **3 days**.

At every window the model sees the current store state, can inspect useful signals, and then commits one business action. The environment returns the next state plus reward signals such as profit, bank balance, customer satisfaction, sales capacity, and inventory value.

```mermaid
flowchart LR
    A[Episode seeds<br/>19 start dates] --> B[SFT traces]
    B --> C[SFT warmup<br/>Tinker API]
    C --> D[Long-horizon rollout loop]
    D --> E[30 decision windows<br/>90 simulated days]
    E --> F[Metrics CSVs]
    F --> G[Graphs + model insights]
```

## Pipeline

### 1. Data And SFT

We start from stored Fashion Store episodes and trace data. The SFT stage teaches the model the basic format of the task: how to read observations, use tools, reason about inventory and demand, and emit valid store actions.

For SFT, we used the **Tinker API**. This gives the model a supervised warmup before it is evaluated in longer rollouts.

### 2. Long-Horizon Environment Loop

After SFT, the model is tested inside the simulator. The important part is not one isolated answer, but whether decisions stay good over many steps.

Each decision window works like this:

```mermaid
flowchart TD
    A[Store observation] --> B[Model reasons about state]
    B --> C{Need more info?}
    C -->|Yes| D[Use tools:<br/>buying search, social media, notes]
    D --> B
    C -->|No| E[Emit JSON action]
    E --> F[Environment advances 3 days]
    F --> G[Reward + business metrics logged]
    G --> H{30 windows done?}
    H -->|No| A
    H -->|Yes| I[Episode score]
```

The loop is designed to measure long-term business behavior. A model can look good early, but still fail if it over-buys inventory, loses customer satisfaction, or cannot preserve cash late in the run.

### 3. Evaluation

All models are evaluated on the same 19 episode dates. For each episode we record:

- `score`: average reward across 30 windows.
- `total_reward`: sum of window rewards.
- `ending_profit`: final profit at the end of the episode.
- `bank_balance`: available cash over time.
- `customer_satisfaction`: demand and service health.
- `daily_sales_capacity`: how much the store can sell per day.
- `inventory_value`: capital tied up in stock.

## Graphs

<p align="center">
  <img src="analysis_outputs/charts/episode_score_by_model.svg" width="48%" />
  <img src="analysis_outputs/charts/ending_profit_delta_gpt_minus_mini.svg" width="48%" />
</p>

**Episode score by model** compares the final score for each model across all episode dates. It shows whether a model is consistently good or only strong on a few lucky starting conditions.

**Ending profit delta** compares GPT-5.4 against GPT-5.4-mini. GPT-5.4 has higher upside in the best episodes, while GPT-5.4-mini is more stable and much faster on average.

<p align="center">
  <img src="analysis_outputs/charts/avg_environment_reward_by_step.svg" width="48%" />
  <img src="analysis_outputs/charts/avg_bank_balance_by_step.svg" width="48%" />
</p>

**Average environment reward by step** shows how reward changes through the 30-window horizon. This is the main quality signal for whether the strategy holds up over time.

**Average bank balance by step** shows cash discipline. A strong model should grow cash without starving inventory or service quality.

<p align="center">
  <img src="analysis_outputs/charts/avg_customer_satisfaction_by_step.svg" width="48%" />
  <img src="analysis_outputs/charts/avg_daily_sales_capacity_by_step.svg" width="48%" />
</p>

**Customer satisfaction** tells us whether decisions keep customers happy as the run gets longer. Drops here usually mean the model is chasing short-term cash while damaging demand.

**Daily sales capacity** shows whether the model builds a larger store operation over time. Higher capacity is useful only if cash and satisfaction remain healthy.

<p align="center">
  <img src="analysis_outputs/charts/avg_inventory_value_by_step.svg" width="60%" />
</p>

**Inventory value** shows how much money is tied up in stock. The best behavior is balanced: enough inventory to support sales, but not so much that the store becomes cash-poor.

## Key Results

The trained long-horizon variant has the strongest average score among the trained models: **0.5167** mean score, compared with **0.5148** for the SFT model. It also improves mean ending profit from about **555k** to **775k**.

GPT-5.4 has the highest single-run upside, reaching **0.5612** score and **4.38M** best ending profit, but it is less stable across episodes. GPT-5.4-mini is more consistent and faster, with **0.5096** mean score and about **219s** average runtime compared with **500s** for GPT-5.4.

At the final decision step, the long-horizon trained variant keeps the best average reward among the reported models (**0.5044**) and the highest sales capacity (**349/day**), while maintaining a healthy bank balance around **4.12M**.

## Main Insight

The graphs show that long-horizon performance is about balance. The model cannot only maximize immediate reward. It has to preserve cash, avoid inventory traps, keep customer satisfaction alive, and grow sales capacity slowly enough that the store remains profitable through all 30 windows.
