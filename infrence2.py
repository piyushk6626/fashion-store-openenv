"""
Trace-heavy inference runner for the Fashion Store OpenEnv environment.

This is a second edition of ``infranse.py``. It keeps the same task loop and
OpenAI/tool behavior, but writes one Markdown trace file per decision day under:

    STORE_RUN_LOG_DIR/<task>_<UTCstamp>_infrence2/day_XXX_step_YY.md

Each day file records:
- the exact LLM context/messages before every model call
- the available tool schemas sent to the model
- the assistant output for each round
- each tool call name, arguments, and result
- the final parsed action submitted to ``env.step``
- the environment result after the 3-day commit window

Required env vars:
    OPENAI_API_KEY - OpenAI API key

Optional:
    OPENAI_MODEL       - model identifier (default inherited from infranse.py)
    MODEL_NAME         - legacy model override, used if OPENAI_MODEL is unset
    OPENAI_BASE_URL    - custom OpenAI-compatible endpoint
    ENV_URL            - OpenEnv server URL (default inherited from infranse.py)
    STORE_RUN_LOG_DIR  - directory for trace logs (default inherited from infranse.py)
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI

try:
    from .client import FashionstoreenvEnv
    from .infranse import (
        BENCHMARK,
        ENV_URL,
        MODEL_NAME,
        OPENAI_API_KEY,
        OPENAI_BASE_URL,
        STORE_RUN_LOG_DIR,
        TASKS,
        _action_summary_for_stdout,
        _assistant_message_with_tool_calls,
        _build_action_history_summary,
        _build_task_system_prompt as _build_base_task_system_prompt,
        _execute_tool_call,
        _extract_inline_tool_calls,
        _format_observation,
        _message_content_text,
        _openai_tool_definitions,
        _parse_action,
        _sanitize_action_for_observation,
        _tool_call_arguments,
        _tool_call_id,
        _tool_call_name,
        log_end,
        log_start,
        log_step,
        parse_llm_action_json,
    )
    from .models import FashionstoreenvAction, FashionstoreenvObservation
except ImportError:  # pragma: no cover - supports direct script execution
    from client import FashionstoreenvEnv
    from infranse import (
        BENCHMARK,
        ENV_URL,
        MODEL_NAME,
        OPENAI_API_KEY,
        OPENAI_BASE_URL,
        STORE_RUN_LOG_DIR,
        TASKS,
        _action_summary_for_stdout,
        _assistant_message_with_tool_calls,
        _build_action_history_summary,
        _build_task_system_prompt as _build_base_task_system_prompt,
        _execute_tool_call,
        _extract_inline_tool_calls,
        _format_observation,
        _message_content_text,
        _openai_tool_definitions,
        _parse_action,
        _sanitize_action_for_observation,
        _tool_call_arguments,
        _tool_call_id,
        _tool_call_name,
        log_end,
        log_start,
        log_step,
        parse_llm_action_json,
    )
    from models import FashionstoreenvAction, FashionstoreenvObservation

PACKAGE_DIR = Path(__file__).resolve().parent

load_dotenv(PACKAGE_DIR / ".env")


TOOL_USE_SYSTEM_PROMPT_ADDENDUM = """\
## Tool-First Trend Strategy

Your task is to maximize profit by identifying long-term trend buildup. Use the
available tools aggressively before deciding the final action, especially to
search social media signals, current fashion trends, product demand, customer
interest, inventory options, and pricing opportunities.

Look for what customers currently want to buy, where demand is rising, and which
trend direction is likely to continue over the next decision windows. Use those
signals to decide what to order, including exact product names returned by tool
searches.

Increase prices carefully for fast-moving, high-demand, trending products when
the store can protect margin without killing sales. Reduce prices or add
discounts for slow-moving products when that can improve sell-through, cash
flow, and customer satisfaction.

Do not guess when tools can provide useful evidence. Prefer multiple targeted
tool calls over a shallow decision, but call at most 10 tools in one assistant
turn before waiting for results. Then submit the final bundled action as ONLY
valid JSON.

"""


def _build_task_system_prompt(task: dict[str, Any]) -> str:
    return f"{_build_base_task_system_prompt(task)}\n\n{TOOL_USE_SYSTEM_PROMPT_ADDENDUM}"


@dataclass
class ToolCallTrace:
    """One tool call requested by the assistant and executed by the runner."""

    call_id: str
    name: str
    arguments: dict[str, Any]
    result_json: str


@dataclass
class LLMRoundTrace:
    """One model call, including the full context sent before the call."""

    round_number: int
    context_messages: list[dict[str, Any]]
    tool_definitions: list[dict[str, Any]]
    assistant_message: dict[str, Any]
    finish_reason: str | None = None
    response_id: str | None = None
    response_model: str | None = None
    usage: dict[str, Any] | None = None
    tool_calls: list[ToolCallTrace] = field(default_factory=list)


@dataclass
class LLMTrace:
    """Trace for all LLM rounds in one decision step."""

    final_response: str
    rounds: list[LLMRoundTrace]
    exhausted_tool_rounds: bool = False


def _jsonable(value: Any) -> Any:
    """Return a JSON-safe representation for trace files."""
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump())
    if hasattr(value, "dict"):
        return _jsonable(value.dict())
    try:
        json.dumps(value)
    except TypeError:
        return str(value)
    return value


def _json_dumps(value: Any) -> str:
    return json.dumps(_jsonable(value), ensure_ascii=False, indent=2)


def _copy_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return _jsonable(messages)


def _message_to_trace_dict(
    message: Any, tool_calls: list[Any] | None = None
) -> dict[str, Any]:
    tool_calls = (
        tool_calls
        if tool_calls is not None
        else getattr(message, "tool_calls", None) or []
    )
    serialized_tool_calls = [
        tool_call.model_dump() if hasattr(tool_call, "model_dump") else dict(tool_call)
        for tool_call in tool_calls
    ]
    return {
        "role": "assistant",
        "content": _message_content_text(message),
        "tool_calls": serialized_tool_calls,
    }


def _response_usage(response: Any) -> dict[str, Any] | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    return _jsonable(usage)


def _history_section(action_history: list[str]) -> str:
    if not action_history:
        return "=== Your Past Actions & Outcomes ===\nNo actions taken yet (first step)."

    history_text = "\n\n".join(action_history[-5:])
    return (
        f"=== Your Past Actions & Outcomes (last {min(len(action_history), 5)} steps) ===\n"
        f"{history_text}"
    )


def _build_user_message(
    *,
    step: int,
    observation_text: str,
    last_reward: float,
    action_history: list[str],
) -> str:
    return (
        f"Step {step} | Last reward: {last_reward:+.4f}\n\n"
        f"{_history_section(action_history)}\n\n"
        f"Current observation:\n{observation_text}\n\n"
        "Decide your next action. Respond with ONLY valid JSON."
    )


async def fetch_llm_traced_response(
    client: AsyncOpenAI,
    env: FashionstoreenvEnv,
    step: int,
    obs: FashionstoreenvObservation,
    observation_text: str,
    last_reward: float,
    action_history: list[str],
    task_system_prompt: str,
    *,
    model_name: str | None = None,
    max_tool_rounds: int = 10,
) -> LLMTrace:
    """Call the model and capture all context, outputs, and tool calls."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": task_system_prompt},
        {
            "role": "user",
            "content": _build_user_message(
                step=step,
                observation_text=observation_text,
                last_reward=last_reward,
                action_history=action_history,
            ),
        },
    ]
    tools = _openai_tool_definitions(obs)
    tool_names = [str((tool.get("function") or {}).get("name") or "") for tool in tools]
    rounds: list[LLMRoundTrace] = []

    selected_model = model_name or MODEL_NAME
    for round_number in range(1, max_tool_rounds + 1):
        request_kwargs: dict[str, Any] = {
            "model": selected_model,
            "messages": messages,
            "response_format": {"type": "json_object"},
        }
        if tools:
            request_kwargs["tools"] = tools
            request_kwargs["tool_choice"] = "auto"
            request_kwargs["parallel_tool_calls"] = True

        context_snapshot = _copy_messages(messages)
        tool_snapshot = _jsonable(tools)
        response = await client.chat.completions.create(**request_kwargs)
        choice = response.choices[0]
        message = choice.message
        tool_calls = getattr(message, "tool_calls", None) or []
        if not tool_calls:
            tool_calls = _extract_inline_tool_calls(
                _message_content_text(message),
                valid_tool_names=tool_names,
            )
        round_trace = LLMRoundTrace(
            round_number=round_number,
            context_messages=context_snapshot,
            tool_definitions=tool_snapshot,
            assistant_message=_message_to_trace_dict(message, list(tool_calls)),
            finish_reason=getattr(choice, "finish_reason", None),
            response_id=getattr(response, "id", None),
            response_model=getattr(response, "model", None),
            usage=_response_usage(response),
        )
        rounds.append(round_trace)

        if not tool_calls:
            return LLMTrace(final_response=message.content or "", rounds=rounds)

        messages.append(_assistant_message_with_tool_calls(message, list(tool_calls), content=""))
        for tool_call in tool_calls:
            result_json = await _execute_tool_call(env, tool_call)
            round_trace.tool_calls.append(
                ToolCallTrace(
                    call_id=_tool_call_id(tool_call),
                    name=_tool_call_name(tool_call),
                    arguments=_tool_call_arguments(tool_call),
                    result_json=result_json,
                )
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": _tool_call_id(tool_call),
                    "content": result_json,
                }
            )

    return LLMTrace(final_response="{}", rounds=rounds, exhausted_tool_rounds=True)


class DailyTraceLogSet:
    """Write one trace file per decision day plus a run summary."""

    def __init__(self, root_dir: Path, task: str, model: str) -> None:
        root_dir.mkdir(parents=True, exist_ok=True)
        self.root_dir = root_dir
        self.task = task
        self.model = model
        self.started_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    def day_path(self, *, day: int, step: int) -> Path:
        return self.root_dir / f"day_{day:03d}_step_{step:02d}.md"

    def write_day(
        self,
        *,
        step: int,
        decision_day: int,
        committed_start_day: int,
        committed_end_day: int,
        observation_text: str,
        reward_input: float,
        llm_trace: LLMTrace,
        model_action: dict[str, Any],
        submitted_action: dict[str, Any],
        action_summary: str,
        env_reward: float,
        done: bool,
        error: str | None,
        next_obs: FashionstoreenvObservation,
    ) -> None:
        path = self.day_path(day=decision_day, step=step)
        with path.open("w", encoding="utf-8") as f:
            f.write(f"# Day {decision_day} Step {step} Trace\n\n")
            f.write(f"- **Task**: {self.task}\n")
            f.write(f"- **Model**: {self.model}\n")
            f.write(f"- **Started**: {self.started_at}\n")
            f.write(f"- **Decision day**: {decision_day}\n")
            f.write(f"- **Committed days**: {committed_start_day}-{committed_end_day}\n")
            f.write(f"- **Reward shown to LLM**: {reward_input:+.4f}\n")
            f.write(f"- **Environment reward**: {env_reward:+.4f}\n")
            f.write(f"- **Done**: {'yes' if done else 'no'}\n")
            if error:
                f.write(f"- **Error**: {error}\n")
            if llm_trace.exhausted_tool_rounds:
                f.write("- **Tool round limit**: exhausted before final JSON action\n")
            f.write("\n")

            f.write("## Observation Context\n\n")
            f.write("This is the observation text embedded in the user message for this day.\n\n")
            f.write("```text\n")
            f.write(observation_text)
            f.write("\n```\n\n")

            f.write("## LLM Rounds\n\n")
            for round_trace in llm_trace.rounds:
                f.write(f"### Round {round_trace.round_number} Context Sent To LLM\n\n")
                f.write("#### Messages\n\n")
                f.write("```json\n")
                f.write(_json_dumps(round_trace.context_messages))
                f.write("\n```\n\n")

                f.write("#### Tools Available\n\n")
                f.write("```json\n")
                f.write(_json_dumps(round_trace.tool_definitions))
                f.write("\n```\n\n")

                f.write(f"### Round {round_trace.round_number} LLM Output\n\n")
                response_meta = {
                    "response_id": round_trace.response_id,
                    "model": round_trace.response_model,
                    "finish_reason": round_trace.finish_reason,
                    "usage": round_trace.usage,
                }
                f.write("#### Response Metadata\n\n")
                f.write("```json\n")
                f.write(_json_dumps(response_meta))
                f.write("\n```\n\n")

                f.write("#### Assistant Message\n\n")
                f.write("```json\n")
                f.write(_json_dumps(round_trace.assistant_message))
                f.write("\n```\n\n")

                f.write("#### Tool Calls Executed\n\n")
                if not round_trace.tool_calls:
                    f.write("None.\n\n")
                for tool_call in round_trace.tool_calls:
                    f.write(f"- **Tool**: `{tool_call.name}`\n")
                    f.write(f"- **Tool call id**: `{tool_call.call_id}`\n")
                    f.write("- **Arguments**:\n\n")
                    f.write("```json\n")
                    f.write(_json_dumps(tool_call.arguments))
                    f.write("\n```\n\n")
                    f.write("- **Result**:\n\n")
                    f.write("```json\n")
                    f.write(tool_call.result_json)
                    f.write("\n```\n\n")

            f.write("## Final LLM Response\n\n")
            f.write("```json\n")
            f.write(llm_trace.final_response)
            f.write("\n```\n\n")

            f.write("## Action JSON\n\n")
            f.write(f"- **Summary**: {action_summary or '-'}\n")
            f.write("- **Environment tool called**: `env.step`\n\n")
            f.write("### Model Action JSON\n\n")
            f.write("```json\n")
            f.write(_json_dumps(model_action))
            f.write("\n```\n\n")

            f.write("### Actual `env.step` Payload\n\n")
            f.write("```json\n")
            f.write(_json_dumps(submitted_action))
            f.write("\n```\n\n")

            self._write_store_result(f=f, obs=next_obs)

    def _write_store_result(self, *, f: Any, obs: FashionstoreenvObservation) -> None:
        store = obs.store
        inventory_value = sum(item.stock_value for item in obs.stock)
        f.write("## Environment Result\n\n")
        f.write("| Metric | Value |\n")
        f.write("|---|---|\n")
        f.write(f"| New day | {store.day} |\n")
        f.write(f"| Date | {store.date} |\n")
        f.write(f"| Bank balance INR | {store.bank_balance_inr:,.2f} |\n")
        f.write(f"| Inventory value INR | {inventory_value:,.2f} |\n")
        f.write(f"| Total assets INR | {store.bank_balance_inr + inventory_value:,.2f} |\n")
        f.write(f"| Cumulative profit INR | {store.cumulative_profit_inr:,.2f} |\n")
        f.write(f"| Customer satisfaction | {store.customer_satisfaction:.1f} |\n")
        f.write(f"| Daily sales capacity | {store.daily_sales_capacity:.1f} |\n")
        f.write(f"| Active action IDs | {store.active_action_ids} |\n\n")

        f.write("### SKU Sales In Last 3 Days\n\n")
        if obs.recent_sales:
            f.write("| SKU | Product | Units sold | Revenue INR |\n")
            f.write("|---|---|---:|---:|\n")
            for sale in obs.recent_sales[:25]:
                f.write(
                    f"| {sale.id} | {sale.product_name} | "
                    f"{sale.units_sold:.1f} | {sale.revenue_inr:,.2f} |\n"
                )
            f.write("\n")
        else:
            f.write("None.\n\n")

        if obs.metadata:
            f.write("### Observation Metadata\n\n")
            f.write("```json\n")
            f.write(_json_dumps(obs.metadata))
            f.write("\n```\n\n")

    def write_summary(
        self,
        *,
        steps: int,
        score: float,
        success: bool,
        rewards: list[float],
    ) -> None:
        path = self.root_dir / "summary.md"
        with path.open("w", encoding="utf-8") as f:
            f.write("# Infrence2 Run Summary\n\n")
            f.write(f"- **Task**: {self.task}\n")
            f.write(f"- **Model**: {self.model}\n")
            f.write(f"- **Started**: {self.started_at}\n")
            f.write(f"- **Steps completed**: {steps}\n")
            f.write(f"- **Score**: {score:.4f}\n")
            f.write(f"- **Success**: {'yes' if success else 'no'}\n")
            if rewards:
                f.write(f"- **Average reward**: {sum(rewards) / len(rewards):.4f}\n")
                f.write(f"- **Minimum reward**: {min(rewards):.4f}\n")
                f.write(f"- **Maximum reward**: {max(rewards):.4f}\n")
                f.write(f"- **All rewards**: {', '.join(f'{reward:.4f}' for reward in rewards)}\n")
            f.write("\n## Day Files\n\n")
            for day_file in sorted(self.root_dir.glob("day_*_step_*.md")):
                f.write(f"- [{day_file.name}]({day_file.name})\n")


def _safe_task_name(task_name: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in task_name)


def _last_window_profit(profit_history: list[float], cumulative_profit: float) -> float:
    if len(profit_history) < 2:
        return 0.0
    lookback = min(len(profit_history) - 1, 1)
    return cumulative_profit - profit_history[-1 - lookback]


async def run_task(
    llm_client: AsyncOpenAI,
    task: dict[str, Any],
) -> float:
    """Run a single task episode and return the clamped score."""
    task_name = task["name"]
    max_steps = task["max_steps"]
    threshold = task["success_threshold"]
    task_system_prompt = _build_task_system_prompt(task)

    action_history: list[str] = []
    rewards: list[float] = []
    profit_history: list[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    trace_dir = Path(STORE_RUN_LOG_DIR) / f"{_safe_task_name(task_name)}_{ts}_infrence2"
    trace_logger = DailyTraceLogSet(trace_dir, task=task_name, model=MODEL_NAME)
    print(f"[DEBUG] Per-day trace logs: {trace_dir.resolve()}", flush=True)

    env = FashionstoreenvEnv(base_url=ENV_URL)

    try:
        result = await env.reset()
        obs = result.observation
        obs_text = _format_observation(obs)
        last_reward = 0.0
        profit_history.append(obs.store.cumulative_profit_inr)

        for step in range(1, max_steps + 1):
            if obs.done:
                break

            decision_day = obs.store.day
            observation_text_for_llm = obs_text
            reward_input_to_llm = last_reward
            raw_action: dict[str, Any] = {}
            action = FashionstoreenvAction()
            action_str = ""
            error = None
            llm_trace = LLMTrace(final_response="", rounds=[])

            try:
                llm_trace = await fetch_llm_traced_response(
                    llm_client,
                    env,
                    step,
                    obs,
                    observation_text_for_llm,
                    last_reward,
                    action_history,
                    task_system_prompt,
                )
                raw_action = parse_llm_action_json(llm_trace.final_response)
                action = _parse_action(raw_action)
                action = _sanitize_action_for_observation(action, obs)
                action_str = _action_summary_for_stdout(raw_action)
            except Exception as exc:
                print(f"[DEBUG] Action parse/LLM error at step {step}: {exc}", flush=True)
                raw_action = {}
                action = FashionstoreenvAction()
                action_str = "(parse failed)"
                error = str(exc)

            submitted_action = _jsonable(action)
            try:
                result = await env.step(action)
            except Exception as exc:
                print(f"[DEBUG] Step error at step {step}: {exc}", flush=True)
                action = FashionstoreenvAction()
                action_str = "(step failed; submitted pass action)"
                error = str(exc)
                submitted_action = _jsonable(action)
                try:
                    result = await env.step(action)
                except Exception as retry_exc:
                    print(f"[DEBUG] Pass-step also failed: {retry_exc}", flush=True)
                    error = str(retry_exc)
                    break

            obs = result.observation
            reward = result.reward or 0.0
            done = result.done

            rewards.append(reward)
            steps_taken = step
            obs_text = _format_observation(obs)
            last_reward = reward

            store = obs.store
            cumulative_profit = store.cumulative_profit_inr
            profit_history.append(cumulative_profit)
            last_3_day_profit = _last_window_profit(profit_history, cumulative_profit)

            log_step(
                step=step,
                action=action_str,
                reward=reward,
                done=done,
                error=error,
            )

            trace_logger.write_day(
                step=step,
                decision_day=decision_day,
                committed_start_day=decision_day,
                committed_end_day=store.day - 1,
                observation_text=observation_text_for_llm,
                reward_input=reward_input_to_llm,
                llm_trace=llm_trace,
                model_action=raw_action,
                submitted_action=submitted_action,
                action_summary=action_str,
                env_reward=reward,
                done=done,
                error=error,
                next_obs=obs,
            )

            action_history.append(
                _build_action_history_summary(step, raw_action, reward, obs)
            )
            if last_3_day_profit < 0:
                action_history.append(
                    f"[Step {step} detail] Last committed window lost "
                    f"INR {abs(last_3_day_profit):,.0f}."
                )

            if done:
                break

        score = sum(rewards) / (max_steps * 1.0) if max_steps > 0 else 0.0
        score = min(max(score, 0.0), 1.0)
        success = score >= threshold

    finally:
        try:
            trace_logger.write_summary(
                steps=steps_taken,
                score=score,
                success=success,
                rewards=rewards,
            )
        except Exception as exc:
            print(f"[DEBUG] trace log summary error: {exc}", flush=True)
        try:
            await env.close()
        except Exception as exc:
            print(f"[DEBUG] env.close() error (container cleanup): {exc}", flush=True)
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score


async def main() -> None:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to your environment or .env file.")

    client_kwargs: dict[str, Any] = {"api_key": OPENAI_API_KEY}
    if OPENAI_BASE_URL:
        client_kwargs["base_url"] = OPENAI_BASE_URL

    llm_client = AsyncOpenAI(**client_kwargs)

    print(f"[DEBUG] Starting inference2 with model={MODEL_NAME}", flush=True)
    print(f"[DEBUG] OPENAI_BASE_URL={OPENAI_BASE_URL or 'OpenAI default'}", flush=True)
    print(f"[DEBUG] ENV_URL={ENV_URL}", flush=True)
    print(f"[DEBUG] Tasks: {[task['name'] for task in TASKS]}", flush=True)

    all_scores: list[float] = []

    for task in TASKS:
        print(f"\n[DEBUG] === Running task: {task['name']} ===", flush=True)
        start_time = time.time()
        task_score = await run_task(llm_client, task)
        elapsed = time.time() - start_time
        all_scores.append(task_score)
        print(
            f"[DEBUG] Task {task['name']} completed: score={task_score:.4f}, "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )

    avg_score = sum(all_scores) / len(all_scores) if all_scores else 0.0
    print(f"\n[DEBUG] All task scores: {all_scores}", flush=True)
    print(f"[DEBUG] Average score: {avg_score:.4f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
