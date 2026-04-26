"""Collect multi-turn tool-calling SFT traces from GPT-5.4 over all 19 episodes.

For each episode seed under ``data/episodes/<date>/`` this script drives an in-process
``FashionstoreenvEnvironment`` through the same multi-round OpenAI-style tool dance
that ``infrence2.py`` uses against the HTTP server (one assistant turn per LLM call,
up to 4 tool rounds per decision window, then a final bundled action).

For each window we persist the **full multi-round message stack** (system, user
observation, assistant-with-tool_calls, tool, ..., assistant-final) plus a
``_meta`` block carrying ``env_reward``, ``episode_date``, ``window_idx``,
``n_tool_rounds``, ``done``, and ``done_reason`` to ``data/sft/sft_traces.jsonl``
so the SFT loader can apply the P30 reward filter and the renderer can train on
the multi-turn structure end-to-end.

Per-episode Markdown trace files are also written under
``logs/sft_collect_<ts>/<episode_date>/`` (one file per decision day, same shape as
``infrence2.DailyTraceLogSet``) so a human can audit the teacher trajectories.

Episodes are independent (own env instance, own seed dir, own log dir), so they
are driven concurrently against the LLM. Concurrency is bounded by
``--max-parallel-episodes`` (default 8) and the shared JSONL handle is
serialised with an ``asyncio.Lock`` to keep records intact.

Usage::

    OPENAI_API_KEY=... python -m fashionStoreEnv.scripts.collect_sft_traces \
        --episodes-root fashionStoreEnv/data/episodes \
        --jsonl-out fashionStoreEnv/data/sft/sft_traces.jsonl \
        --logs-out fashionStoreEnv/logs/sft_collect_<ts> \
        --max-tool-rounds 4 \
        --max-parallel-episodes 8

Required env vars: ``OPENAI_API_KEY``. Optional: ``OPENAI_MODEL``, ``OPENAI_BASE_URL``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI

PACKAGE_DIR = Path(__file__).resolve().parents[1]
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

load_dotenv(PACKAGE_DIR / ".env")

from infranse import (  # noqa: E402
    _action_summary_for_stdout,
    _assistant_message_with_tool_calls,
    _build_action_history_summary,
    _extract_inline_tool_calls,
    _format_observation,
    _message_content_text,
    _openai_tool_definitions,
    _parse_action,
    _sanitize_action_for_observation,
    _tool_call_arguments,
    _tool_call_id,
    _tool_call_name,
    parse_llm_action_json,
)
from infrence2 import (  # noqa: E402
    DailyTraceLogSet,
    LLMRoundTrace,
    LLMTrace,
    ToolCallTrace,
    _build_task_system_prompt,
    _build_user_message,
    _copy_messages,
    _jsonable,
    _message_to_trace_dict,
    _response_usage,
    _safe_task_name,
)
from models import FashionstoreenvAction, FashionstoreenvObservation, NoteOperation  # noqa: E402
from server.fashionStoreEnv_environment import FashionstoreenvEnvironment  # noqa: E402

DEFAULT_EPISODE_INDEX = PACKAGE_DIR / "data" / "episodes" / "index.json"
DEFAULT_JSONL_OUT = PACKAGE_DIR / "data" / "sft" / "sft_traces.jsonl"
DEFAULT_TASK = {
    "name": "fashion_store_90_day_run",
    "description": (
        "Run the fashion store profitably over 30 decision windows (90 simulated days; "
        "each window commits 3 days)."
    ),
    "max_steps": 30,
    "success_threshold": 0.5,
}


def _load_episode_dates(index_path: Path) -> list[str]:
    if not index_path.exists():
        raise FileNotFoundError(f"Episode index not found at {index_path}.")
    with index_path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    episodes = payload.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError(f"Episode index {index_path} did not list any dates.")
    return [str(date) for date in episodes]


def _execute_tool_in_process(
    env: FashionstoreenvEnvironment,
    tool_name: str,
    arguments: dict[str, Any],
) -> Any:
    name = tool_name.lower()
    if name == "buying_search":
        return env.buying_search(
            query=str(arguments.get("query", "")),
            gender=str(arguments.get("gender", "unisex")),
            limit=int(arguments.get("limit", 10)),
        )
    if name == "social_media":
        return env.social_media(
            days=int(arguments.get("days", 3)),
            mode=str(arguments.get("mode", "compact")),
        )
    if name == "edit_notes":
        operations = [
            NoteOperation(
                operation=item["operation"],
                note_id=item.get("note_id"),
                text=item.get("text"),
            )
            for item in arguments.get("operations", [])
            if isinstance(item, dict)
        ]
        return env.edit_notes(operations)
    raise ValueError(f"Unknown tool call {tool_name!r}.")


async def _execute_tool_call_in_process(
    env: FashionstoreenvEnvironment,
    tool_call: Any,
) -> str:
    tool_name = _tool_call_name(tool_call)
    try:
        result = await asyncio.to_thread(
            _execute_tool_in_process,
            env,
            tool_name,
            _tool_call_arguments(tool_call),
        )
        return json.dumps({"ok": True, "result": _jsonable(result)}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


async def _fetch_window_trace(
    *,
    client: AsyncOpenAI,
    model_name: str,
    env: FashionstoreenvEnvironment,
    step: int,
    obs: FashionstoreenvObservation,
    observation_text: str,
    last_reward: float,
    action_history: list[str],
    task_system_prompt: str,
    max_tool_rounds: int,
) -> LLMTrace:
    """Drive one decision window's multi-round LLM exchange in-process."""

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

    for round_number in range(1, max_tool_rounds + 1):
        request_kwargs: dict[str, Any] = {
            "model": model_name,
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
            result_json = await _execute_tool_call_in_process(env, tool_call)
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


def _flatten_messages_for_sft(
    *,
    task_system_prompt: str,
    user_message: str,
    rounds: list[LLMRoundTrace],
) -> list[dict[str, Any]]:
    """Assemble the full assistant/tool/assistant message stack for SFT."""

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": task_system_prompt},
        {"role": "user", "content": user_message},
    ]
    for round_trace in rounds:
        assistant_msg = round_trace.assistant_message
        messages.append(
            {
                "role": "assistant",
                "content": assistant_msg.get("content") or "",
                "tool_calls": assistant_msg.get("tool_calls") or [],
            }
        )
        for tool_call in round_trace.tool_calls:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.call_id,
                    "name": tool_call.name,
                    "content": tool_call.result_json,
                }
            )
    return messages


async def _run_one_episode(
    *,
    client: AsyncOpenAI,
    model_name: str,
    episode_date: str,
    seed_dir: Path,
    task: dict[str, Any],
    jsonl_handle: Any,
    jsonl_lock: asyncio.Lock,
    trace_logger: DailyTraceLogSet,
    max_tool_rounds: int,
) -> dict[str, Any]:
    """Run one episode end-to-end, emitting JSONL + Markdown traces.

    ``jsonl_lock`` serialises writes to the shared ``jsonl_handle`` so concurrent
    episodes don't interleave bytes within a single record.
    """

    task_system_prompt = _build_task_system_prompt(task)
    env = FashionstoreenvEnvironment(data_dir=seed_dir)
    obs = env.reset()
    obs_text = _format_observation(obs)
    last_reward = 0.0
    action_history: list[str] = []
    rewards: list[float] = []
    starting_capital = env._capital(env._runtime)
    starting_profit = float(env._runtime["store"]["cumulative_profit_inr"])

    summary = {
        "episode_date": episode_date,
        "windows": 0,
        "total_reward": 0.0,
        "ending_profit_inr": starting_profit,
        "ending_capital_inr": starting_capital,
        "crashed": False,
        "crash_reason": None,
        "score": 0.0,
    }

    for step in range(1, task["max_steps"] + 1):
        if obs.done:
            break

        decision_day = obs.store.day
        observation_text_for_llm = obs_text
        reward_input_to_llm = last_reward

        user_message = _build_user_message(
            step=step,
            observation_text=observation_text_for_llm,
            last_reward=last_reward,
            action_history=action_history,
        )
        raw_action: dict[str, Any] = {}
        action = FashionstoreenvAction()
        action_str = ""
        error: str | None = None
        llm_trace = LLMTrace(final_response="", rounds=[])

        try:
            llm_trace = await _fetch_window_trace(
                client=client,
                model_name=model_name,
                env=env,
                step=step,
                obs=obs,
                observation_text=observation_text_for_llm,
                last_reward=last_reward,
                action_history=action_history,
                task_system_prompt=task_system_prompt,
                max_tool_rounds=max_tool_rounds,
            )
            raw_action = parse_llm_action_json(llm_trace.final_response)
            action = _parse_action(raw_action)
            action = _sanitize_action_for_observation(action, obs)
            action_str = _action_summary_for_stdout(raw_action)
        except Exception as exc:
            print(
                f"[DEBUG] {episode_date} step {step} parse/LLM error: {exc}",
                flush=True,
            )
            raw_action = {}
            action = FashionstoreenvAction()
            action_str = "(parse failed)"
            error = str(exc)

        submitted_action = _jsonable(action)
        try:
            obs = env.step(action)
        except Exception as exc:
            print(
                f"[DEBUG] {episode_date} step {step} env.step error: {exc}",
                flush=True,
            )
            error = str(exc)
            action = FashionstoreenvAction()
            action_str = "(step failed; submitted pass action)"
            submitted_action = _jsonable(action)
            try:
                obs = env.step(action)
            except Exception as retry_exc:
                error = str(retry_exc)
                print(
                    f"[DEBUG] {episode_date} step {step} pass-step also failed: {retry_exc}",
                    flush=True,
                )
                break

        env_reward = float(obs.reward or 0.0)
        rewards.append(env_reward)
        done = bool(obs.done)
        done_reason = ""
        metadata = obs.metadata or {}
        if isinstance(metadata, dict):
            done_reason = str(metadata.get("done_reason") or "")
        last_reward = env_reward
        obs_text = _format_observation(obs)

        store = obs.store
        summary["windows"] = step
        summary["total_reward"] = float(sum(rewards))
        summary["ending_profit_inr"] = float(store.cumulative_profit_inr)
        summary["ending_capital_inr"] = float(
            store.bank_balance_inr + sum(item.stock_value for item in obs.stock)
        )
        if done and done_reason == "bank_balance_below_zero":
            summary["crashed"] = True
            summary["crash_reason"] = done_reason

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
            env_reward=env_reward,
            done=done,
            error=error,
            next_obs=obs,
        )

        sft_record = {
            "messages": _flatten_messages_for_sft(
                task_system_prompt=task_system_prompt,
                user_message=user_message,
                rounds=llm_trace.rounds,
            ),
            "_meta": {
                "episode_date": episode_date,
                "window_idx": step,
                "decision_day": decision_day,
                "n_tool_rounds": len(llm_trace.rounds) - (0 if llm_trace.exhausted_tool_rounds else 1),
                "exhausted_tool_rounds": bool(llm_trace.exhausted_tool_rounds),
                "env_reward": env_reward,
                "done": done,
                "done_reason": done_reason,
                "starting_capital_inr": float(starting_capital),
                "starting_profit_inr": float(starting_profit),
                "ending_capital_inr": summary["ending_capital_inr"],
                "ending_profit_inr": summary["ending_profit_inr"],
                "model": model_name,
                "parse_error": error,
            },
        }
        async with jsonl_lock:
            jsonl_handle.write(json.dumps(sft_record, ensure_ascii=False) + "\n")
            jsonl_handle.flush()

        action_history.append(
            _build_action_history_summary(step, raw_action, env_reward, obs)
        )

        if done:
            break

    score = summary["total_reward"] / float(task["max_steps"]) if task["max_steps"] else 0.0
    summary["score"] = max(0.0, min(1.0, score))

    trace_logger.write_summary(
        steps=summary["windows"],
        score=summary["score"],
        success=summary["score"] >= task["success_threshold"],
        rewards=rewards,
    )
    return summary


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--episode-index",
        default=str(DEFAULT_EPISODE_INDEX),
        help=f"Path to data/episodes/index.json (default: {DEFAULT_EPISODE_INDEX}).",
    )
    parser.add_argument(
        "--jsonl-out",
        default=str(DEFAULT_JSONL_OUT),
        help=f"JSONL output path (default: {DEFAULT_JSONL_OUT}).",
    )
    parser.add_argument(
        "--logs-out",
        default=None,
        help=(
            "Root directory for per-episode Markdown traces. Defaults to "
            "logs/sft_collect_<utc-timestamp>/."
        ),
    )
    parser.add_argument(
        "--episodes",
        default=None,
        help="Comma-separated list of episode dates to run (default: all 19).",
    )
    parser.add_argument(
        "--max-tool-rounds",
        type=int,
        default=4,
        help="Tool-round cap per window (matches infrence2.py). Default: 4.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_TASK["max_steps"],
        help=f"Decision windows per episode (default: {DEFAULT_TASK['max_steps']}).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override OPENAI_MODEL/MODEL_NAME for this collection run.",
    )
    parser.add_argument(
        "--max-parallel-episodes",
        type=int,
        default=8,
        help=(
            "How many episodes to drive concurrently against the LLM "
            "(default: 8). Each episode owns its own env + log dir; the "
            "shared JSONL handle is protected by an asyncio.Lock. Tune "
            "down if you hit OpenAI rate limits."
        ),
    )
    return parser


async def _main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to your environment or .env file.")

    model_name = args.model or os.getenv("OPENAI_MODEL") or os.getenv("MODEL_NAME") or "gpt-5.4"
    base_url = os.getenv("OPENAI_BASE_URL")
    client_kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = AsyncOpenAI(**client_kwargs)

    episode_index_path = Path(args.episode_index)
    all_dates = _load_episode_dates(episode_index_path)
    if args.episodes:
        requested = {date.strip() for date in args.episodes.split(",") if date.strip()}
        episode_dates = [date for date in all_dates if date in requested]
        missing = requested - set(episode_dates)
        if missing:
            raise ValueError(f"Unknown episode dates requested: {sorted(missing)}.")
    else:
        episode_dates = list(all_dates)

    jsonl_path = Path(args.jsonl_out)
    _ensure_dir(jsonl_path.parent)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    logs_root = (
        Path(args.logs_out)
        if args.logs_out
        else PACKAGE_DIR / "logs" / f"sft_collect_{timestamp}"
    )
    _ensure_dir(logs_root)

    task = dict(DEFAULT_TASK)
    task["max_steps"] = int(args.max_steps)

    max_parallel = max(1, int(args.max_parallel_episodes))

    print(f"[DEBUG] Collecting SFT traces with model={model_name}", flush=True)
    print(f"[DEBUG] Episodes: {episode_dates}", flush=True)
    print(f"[DEBUG] JSONL out: {jsonl_path}", flush=True)
    print(f"[DEBUG] Markdown traces root: {logs_root}", flush=True)
    print(
        f"[DEBUG] max_tool_rounds={args.max_tool_rounds}, "
        f"max_steps={task['max_steps']}, max_parallel_episodes={max_parallel}",
        flush=True,
    )

    safe_task_name = _safe_task_name(task["name"])
    semaphore = asyncio.Semaphore(max_parallel)
    jsonl_lock = asyncio.Lock()
    completed = 0
    total = len(episode_dates)
    overall_start = time.time()

    for episode_date in episode_dates:
        seed_dir = episode_index_path.parent / episode_date
        if not seed_dir.exists():
            raise FileNotFoundError(f"Missing episode seed dir {seed_dir}.")

    with jsonl_path.open("a", encoding="utf-8") as jsonl_handle:

        async def _run_with_limit(episode_date: str) -> dict[str, Any]:
            nonlocal completed
            seed_dir = episode_index_path.parent / episode_date
            episode_log_dir = _ensure_dir(logs_root / episode_date)
            trace_logger = DailyTraceLogSet(
                episode_log_dir / f"{safe_task_name}_infrence2",
                task=task["name"],
                model=model_name,
            )
            async with semaphore:
                print(
                    f"[DEBUG] === Episode {episode_date} START (seed={seed_dir}) ===",
                    flush=True,
                )
                start = time.time()
                summary = await _run_one_episode(
                    client=client,
                    model_name=model_name,
                    episode_date=episode_date,
                    seed_dir=seed_dir,
                    task=task,
                    jsonl_handle=jsonl_handle,
                    jsonl_lock=jsonl_lock,
                    trace_logger=trace_logger,
                    max_tool_rounds=int(args.max_tool_rounds),
                )
                elapsed = time.time() - start
                summary["elapsed_s"] = round(elapsed, 1)
                completed += 1
                print(
                    f"[DEBUG] {episode_date} DONE [{completed}/{total}]: "
                    f"windows={summary['windows']} "
                    f"score={summary['score']:.4f} "
                    f"crashed={summary['crashed']} elapsed={elapsed:.1f}s",
                    flush=True,
                )
                return summary

        results = await asyncio.gather(
            *(_run_with_limit(date) for date in episode_dates),
            return_exceptions=True,
        )

    summaries: list[dict[str, Any]] = []
    for episode_date, result in zip(episode_dates, results):
        if isinstance(result, BaseException):
            print(
                f"[ERROR] Episode {episode_date} raised: {result!r}",
                flush=True,
            )
            summaries.append(
                {
                    "episode_date": episode_date,
                    "windows": 0,
                    "total_reward": 0.0,
                    "ending_profit_inr": 0.0,
                    "ending_capital_inr": 0.0,
                    "crashed": True,
                    "crash_reason": f"exception: {result!r}",
                    "score": 0.0,
                    "elapsed_s": 0.0,
                }
            )
        else:
            summaries.append(result)

    summaries.sort(key=lambda s: str(s.get("episode_date", "")))

    overall_elapsed = time.time() - overall_start
    print(
        f"\n[DEBUG] All {total} episodes finished in {overall_elapsed:.1f}s "
        f"(parallelism={max_parallel}).",
        flush=True,
    )

    summary_path = logs_root / "summary.md"
    with summary_path.open("w", encoding="utf-8") as handle:
        handle.write("# SFT Collection Summary\n\n")
        handle.write(f"- Model: `{model_name}`\n")
        handle.write(f"- JSONL: `{jsonl_path}`\n")
        handle.write(f"- Episodes processed: {len(summaries)}\n")
        handle.write(
            f"- Mean score: {sum(s['score'] for s in summaries) / len(summaries):.4f}\n"
            if summaries else ""
        )
        handle.write(
            f"- Crashed episodes: {sum(1 for s in summaries if s['crashed'])}\n\n"
        )
        handle.write("| Episode | Windows | Score | Total Reward | Ending Profit (₹) | Crashed | Elapsed (s) |\n")
        handle.write("|---|---:|---:|---:|---:|:---:|---:|\n")
        for summary in summaries:
            handle.write(
                f"| {summary['episode_date']} | {summary['windows']} | "
                f"{summary['score']:.4f} | {summary['total_reward']:.4f} | "
                f"{summary['ending_profit_inr']:,.0f} | "
                f"{'yes' if summary['crashed'] else 'no'} | "
                f"{summary.get('elapsed_s', 0):.1f} |\n"
            )

    print(f"\n[DEBUG] Wrote {len(summaries)} episode summaries to {summary_path}", flush=True)
    return 0


def main() -> None:
    raise SystemExit(asyncio.run(_main()))


if __name__ == "__main__":
    main()
