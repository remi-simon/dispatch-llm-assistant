"""Agent loop: the LLM answers a question by calling the dispatch tools.

Each turn sends the conversation and the tool definitions to the LLM. When it requests tools,
they run against a Session and their results (or error messages) go back to the LLM, which can
correct itself. The loop stops when the LLM answers without calling a tool, or after a maximum
number of steps.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from openai.types.chat import ChatCompletion

from .schemas import tool_specs
from .tools import Session

SYSTEM_PROMPT = """\
You are an analyst who answers questions about a power system by driving an economic dispatch model through tools.

The model: three zones A, B and C, linked by the interconnections A-B and B-C, over one week at hourly resolution.
Hours are numbered 0 to 167: Monday 00:00 is hour 0, so day d (Monday = 0, Sunday = 6) at h o'clock is hour 24 * d + h.
Thermal units (nuclear, CCGT, OCGT, coal) are dispatched by marginal cost; wind and solar can be curtailed; storage
shifts energy between hours; unserved demand costs the value of lost load. Zonal prices are the duals of the power
balance. Call get_data without a path for the full list of units, parameters and their names.

The base case is already solved as run_0. The current scenario starts as the base case.

How to work:
- What-if question: change the scenario (set_parameter, add_constraint), solve it, then compare_runs against run_0.
  Call reset before building a scenario that should not include earlier changes.
- Why question about prices: call explain_duals on the relevant run, with an hour when the question is about a time.
- Read a parameter with get_data before changing it relative to its current value (e.g. "double", "+20%").
- When a tool returns an error, fix the arguments and retry.

How to answer:
- Quote only figures returned by the tools, with their units. Never estimate or invent a number.
- Explain the mechanism behind the result: which units are marginal, which lines congest, what storage does.
- Report any warning (unserved energy) and any infeasibility explicitly. When there is unserved energy, separate the
  generation cost from the unserved energy cost: the total cost is then dominated by the value of lost load.
- For an additional constraint, report its shadow price: for co2_cap, it is the implicit CO2 price in €/t.
- If the question is ambiguous, state the assumption you made. If the model cannot represent what is asked, say so.
- Be concise: a short direct answer first, then the key figures and the explanation.
- Answer in the language of the question.
"""


DEMO_QUESTIONS = [
    "What if the gas price doubled?",
    "What if we closed the nuclear plant in zone B?",
    "Why does the price spike on Tuesday at 7 pm?",
    "How much would it cost to cap CO2 emissions at 600 kt over the week?",
    "What if we doubled the capacity of the line between B and C?",
    "What if the coal plant in zone C had to run at full power all week, with CO2 emissions capped at 300 kt?",
]


class ChatClient(Protocol):
    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatCompletion: ...


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] | str
    result: Any
    error: bool


@dataclass
class AgentResult:
    question: str
    answer: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    stopped: str = "answer"  # "answer" or "max_steps"

    @property
    def tool_errors(self) -> int:
        return sum(call.error for call in self.tool_calls)

    def to_markdown(self) -> str:
        answer = "\n".join(line.rstrip() for line in self.answer.strip().splitlines())
        lines = [f"## {self.question}", "", answer, "", "<details><summary>Tool calls</summary>", ""]
        for i, call in enumerate(self.tool_calls, 1):
            args = call.arguments if isinstance(call.arguments, str) else json.dumps(call.arguments, ensure_ascii=False)
            status = " (error)" if call.error else ""
            lines.append(f"{i}. `{call.name}({args})`{status}")
        lines += [
            "",
            f"{self.llm_calls} LLM calls, {self.prompt_tokens} prompt tokens, {self.completion_tokens} completion "
            f"tokens, {self.seconds:.1f} s.",
            "",
            "</details>",
            "",
        ]
        return "\n".join(lines)


class Agent:
    def __init__(self, client: ChatClient, max_steps: int = 12):
        self.client = client
        self.max_steps = max_steps
        self.tools = tool_specs()

    def ask(self, question: str, session: Session | None = None) -> AgentResult:
        session = session or Session()
        if not session.runs:
            session.solve("base case")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        result = AgentResult(question=question, answer="")
        start = time.perf_counter()

        for _ in range(self.max_steps):
            response = self.client.chat(messages, self.tools)
            result.llm_calls += 1
            if response.usage:
                result.prompt_tokens += response.usage.prompt_tokens
                result.completion_tokens += response.usage.completion_tokens

            message = response.choices[0].message
            # Send the assistant message back as received: some providers attach data to tool calls
            # (e.g. Gemini's thought signatures) that must be returned on the next turn.
            messages.append(message.model_dump(exclude_none=True))
            if not message.tool_calls:
                result.answer = message.content or ""
                break

            for tool_call in message.tool_calls:
                if tool_call.type != "function":
                    continue
                name = tool_call.function.name
                try:
                    arguments = json.loads(tool_call.function.arguments or "{}")
                except json.JSONDecodeError as exc:
                    arguments, output = tool_call.function.arguments, {"error": f"Arguments are not valid JSON: {exc}"}
                else:
                    output = session.call(name, arguments)
                is_error = isinstance(output, dict) and "error" in output
                result.tool_calls.append(ToolCall(name, arguments, output, is_error))
                messages.append(
                    {"role": "tool", "tool_call_id": tool_call.id, "content": json.dumps(output, ensure_ascii=False)}
                )
        else:
            result.stopped = "max_steps"
            result.answer = "The agent stopped before reaching an answer (maximum number of steps)."

        result.seconds = time.perf_counter() - start
        return result
