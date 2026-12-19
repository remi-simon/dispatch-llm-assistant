"""Command line: ask questions, run the demo, generate the benchmark, evaluate a model, report, serve the API."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from . import benchmark, evaluation
from .agent import DEMO_QUESTIONS, Agent, AgentResult
from .benchmark import Case
from .grading import Grade
from .llm import PROVIDERS, LLMClient, LLMConfig, ProviderAccessError, QuotaExhaustedError


def _agent(args: argparse.Namespace) -> Agent:
    config = LLMConfig.from_env(provider=args.provider, model=args.model)
    return Agent(LLMClient(config), max_steps=args.max_steps)


def _print(result: AgentResult, show_tools: bool) -> None:
    print(result.answer)
    if show_tools:
        print()
        for call in result.tool_calls:
            flag = "  [error]" if call.error else ""
            print(f"- {call.name}({call.arguments}){flag}")
        print(f"\n{result.llm_calls} LLM calls, {result.prompt_tokens + result.completion_tokens} tokens, ", end="")
        print(f"{result.seconds:.1f} s")


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="dispatch-assistant", description=__doc__)
    parser.add_argument("--provider", choices=sorted(PROVIDERS), help="LLM provider (default: LLM_PROVIDER or gemini)")
    parser.add_argument("--model", help="Model name (default: LLM_MODEL or the provider's default)")
    parser.add_argument("--max-steps", type=int, default=12, help="Maximum number of LLM calls per question")
    commands = parser.add_subparsers(dest="command", required=True)

    ask = commands.add_parser("ask", help="Answer one question")
    ask.add_argument("question")
    ask.add_argument("--show-tools", action="store_true", help="Print the tool calls and usage")

    demo = commands.add_parser("demo", help="Run the demo questions and write a Markdown transcript")
    demo.add_argument("--output", type=Path, default=Path("examples/demo.md"))

    bench = commands.add_parser("benchmark", help="Generate the benchmark cases with the solver (no LLM)")
    bench.add_argument("--per-family", type=int, default=16, help="Maximum number of cases per generated family")
    bench.add_argument("--output", type=Path, default=benchmark.DEFAULT_CASES)

    ev = commands.add_parser("eval", help="Answer the benchmark questions; resumes an interrupted run")
    ev.add_argument("--cases", type=Path, default=benchmark.DEFAULT_CASES)
    ev.add_argument("--family", action="append", help="Only this family (repeatable)")
    ev.add_argument("--split", choices=["generated", "handwritten"])
    ev.add_argument("--per-family", type=int, help="Only the first N cases of each family")
    ev.add_argument("--limit", type=int, help="Only the first N selected cases")
    ev.add_argument("--output", type=Path, help="Results file (default: eval/results/<provider>--<model>.jsonl)")

    rep = commands.add_parser("report", help="Grade the results files and write the Markdown report (no LLM)")
    rep.add_argument("results", nargs="*", type=Path, help="Results files (default: all in eval/results)")
    rep.add_argument("--cases", type=Path, default=benchmark.DEFAULT_CASES)
    rep.add_argument("--output", type=Path, default=evaluation.DEFAULT_REPORT)

    serve = commands.add_parser("serve", help="Run the HTTP API and the demo page (needs the 'api' extra)")
    serve.add_argument("--host", default="127.0.0.1", help="Address to listen on (0.0.0.0 in a container)")
    serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    if args.command == "serve":
        return _serve(args)
    if args.command == "benchmark":
        return _benchmark(args)
    if args.command == "report":
        return _report(args)

    try:
        agent = _agent(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        return _run(args, agent)
    except ProviderAccessError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    except QuotaExhaustedError as exc:
        print(f"error: {exc}", file=sys.stderr)
        if args.command == "eval":
            print("Finished cases are saved: run the same command again to resume.", file=sys.stderr)
        return 3


def _serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from .api import create_app
    except ImportError:
        print("error: the API needs the 'api' extra: uv sync --extra api", file=sys.stderr)
        return 2
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider
    if args.model:
        os.environ["LLM_MODEL"] = args.model
    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    cases = benchmark.generate(args.per_family, progress=lambda msg: print(msg, file=sys.stderr))
    benchmark.save(cases, args.output)
    print(f"{len(cases)} cases written to {args.output}", file=sys.stderr)
    return 0


def _report(args: argparse.Namespace) -> int:
    cases = benchmark.load(args.cases)
    paths = args.results or sorted(evaluation.DEFAULT_RESULTS.glob("*.jsonl"))
    text = evaluation.report(evaluation.load_results(paths, cases), cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text)
    print(text)
    print(f"Report written to {args.output}", file=sys.stderr)
    return 0


def _eval(args: argparse.Namespace, agent: Agent) -> int:
    if not isinstance(agent.client, LLMClient):
        raise TypeError("eval needs an LLMClient")
    config = agent.client.config
    cases = evaluation.select(benchmark.load(args.cases), args.family, args.split, args.per_family, args.limit)
    output = args.output or evaluation.results_path(config.provider, config.model)
    todo = len(cases) - len(set(evaluation.load_records(output)) & {c.id for c in cases})
    print(f"{config.provider} / {config.model}: {todo} of {len(cases)} cases to answer -> {output}", file=sys.stderr)

    def progress(case: Case, record: dict[str, object], grade: Grade) -> None:
        verdict = "ok  " if grade.answer_ok else "FAIL"
        print(f"  {verdict} {case.id}  {record['llm_calls']} LLM calls  {grade.failure}", file=sys.stderr)

    evaluation.run(agent, cases, output, progress)
    print("Done. Run `dispatch-assistant report` for the metrics.", file=sys.stderr)
    return 0


def _run(args: argparse.Namespace, agent: Agent) -> int:
    if args.command == "ask":
        _print(agent.ask(args.question), args.show_tools)
        return 0
    if args.command == "eval":
        return _eval(args, agent)

    config = agent.client.config if isinstance(agent.client, LLMClient) else None
    model = f"{config.provider} / {config.model}" if config else "unknown model"
    sections = [f"# Demo questions\n\nAnswers generated by `{model}` with `dispatch-assistant demo`.\n"]
    for question in DEMO_QUESTIONS:
        print(f"> {question}", file=sys.stderr)
        result = agent.ask(question)
        print(f"  {result.llm_calls} LLM calls, {result.tool_errors} tool errors, {result.stopped}", file=sys.stderr)
        sections.append(result.to_markdown())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(sections))
    print(f"Transcript written to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
