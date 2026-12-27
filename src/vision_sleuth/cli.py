"""Command-line interface for running VisionSleuth investigations."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from vision_sleuth.agent.state_machine import VisionSleuthAgent
from vision_sleuth.agent.trace import AgentBudget, AgentMode
from vision_sleuth.core.config import FoveatedConfig, VisionSleuthConfig
from vision_sleuth.models import ExpertPool
from vision_sleuth.providers import create_provider, load_env_file


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vision-sleuth",
        description="Active visual reasoning and traceable forensic agent CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Run a single active visual investigation.")
    run_cmd.add_argument("--image", required=True, help="Path to input image.")
    run_cmd.add_argument("--query", required=True, help="Question to investigate.")
    run_cmd.add_argument(
        "--provider",
        default="gemini",
        help="VLM provider (gemini, openai, anthropic, openai_compat, local, ollama, vllm, llamacpp).",
    )
    run_cmd.add_argument("--model", default=None, help="Model ID for the selected provider.")
    run_cmd.add_argument("--base-url", default=None, help="Optional API base URL override.")
    run_cmd.add_argument("--api-key", default=None, help="Optional explicit API key override.")
    run_cmd.add_argument(
        "--mode",
        choices=[m.value for m in AgentMode],
        default=AgentMode.FULL.value,
        help="Agent ablation mode (pure, crop_only, full).",
    )
    run_cmd.add_argument("--trace-out", default=None, help="Output path for TraceRecord JSON.")
    run_cmd.add_argument(
        "--evidence-out",
        default=None,
        help="Output path for annotated root evidence PNG.",
    )
    run_cmd.add_argument("--max-steps", type=int, default=12, help="Max VLM planning calls.")
    run_cmd.add_argument("--max-usd", type=float, default=0.50, help="Hard USD budget cap.")
    run_cmd.add_argument(
        "--max-wall-time-s",
        type=float,
        default=180.0,
        help="Hard wall-clock budget in seconds.",
    )
    run_cmd.add_argument(
        "--overview-max-side",
        type=int,
        default=768,
        help="Long-side resolution cap for initial foveated overview.",
    )
    run_cmd.add_argument(
        "--zoom-max-side",
        type=int,
        default=1024,
        help="Long-side resolution cap for local zoom crops.",
    )
    run_cmd.add_argument(
        "--env-file",
        default=".env",
        help="Optional .env file loaded before provider initialization.",
    )
    run_cmd.add_argument(
        "--image-format",
        choices=["png", "jpeg"],
        default="png",
        help="Encoding format for images sent to VLM providers.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        if args.env_file:
            load_env_file(args.env_file)

        provider = create_provider(
            provider=args.provider,
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
        )
        try:
            config = VisionSleuthConfig(
                foveated=FoveatedConfig(
                    overview_max_side=args.overview_max_side,
                    zoom_max_side=args.zoom_max_side,
                )
            )
            budget = AgentBudget(
                max_steps=args.max_steps,
                max_usd=args.max_usd,
                max_wall_time_s=args.max_wall_time_s,
            )
            mode = AgentMode(args.mode)
            expert_pool = ExpertPool() if mode == AgentMode.FULL else None
            agent = VisionSleuthAgent(
                provider=provider,
                mode=mode,
                budget=budget,
                config=config,
                expert_pool=expert_pool,
                image_format=args.image_format,
            )
            trace = agent.run(
                image=Path(args.image),
                query=args.query,
                trace_out=args.trace_out,
                evidence_out=args.evidence_out,
            )
        finally:
            provider.close()

        print(f"Answer: {trace.final_answer}")
        print(
            f"StopReason={trace.stop_reason} | Mode={trace.mode.value} | "
            f"Steps={trace.total_steps} | Citations={len(trace.citations)} | "
            f"Tokens(p/i/c)={trace.total_prompt_tokens}/{trace.total_image_tokens}/{trace.total_completion_tokens} | "
            f"USD=${trace.total_estimated_usd:.6f} | Latency={trace.total_latency_ms:.1f}ms"
        )
        if args.trace_out:
            print(f"Trace saved: {args.trace_out}")
        if args.evidence_out:
            print(f"Evidence saved: {args.evidence_out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
