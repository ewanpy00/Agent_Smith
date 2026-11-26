"""Turn an LLM response into Python code for the sandbox (subject V.1, item 2).

Models are trained on different tool-calling styles, so four formats are accepted:

  (a) ```python ... ``` <end_code>                              primary
  (b) <invoke name="tool"><parameter name="p">v</parameter></invoke>  Anthropic-style XML
  (c) <tool_call>{"name": "tool", "arguments": {...}}</tool_call>    Hermes / JSON
  (d) Action: tool / Action Input: {...}                         ReAct

(b)-(d) are converted into equivalent Python calls (`result = tool(p=...)` followed by
`print(result)`), so the sandbox only ever sees Python. Whatever was guessed or
repaired is reported in `warnings`, which the agent loop shows to the LLM: the model
must never be left wondering how its reply was read.
"""
from __future__ import annotations

import ast
import json
import keyword
import re
from dataclasses import dataclass, field
from typing import Any, Collection, Dict, List, Optional, Tuple

END_CODE = "<end_code>"
FORMAT_HINT = (
    "Reply with 'Thought:' (one or two sentences), then 'Code:' and exactly one block:\n"
    "```python\n# your code\n```" + END_CODE
)
PYTHON_LANGS = {"python", "py", "python3", "py3", "tool_code"}
# Function-call names some models use to mean "run this Python code".
PYTHON_TOOL_NAMES = {
    "python", "python_interpreter", "ipython", "code_interpreter",
    "execute_python", "run_python", "execute_code", "run_code",
}

_THINK_RE = re.compile(r"<(think|thinking|reasoning)>.*?(?:</\1>|\Z)", re.S | re.I)
_NS = r"(?:[\w-]+:)?"  # optional XML namespace prefix such as "antml:"
_INVOKE_RE = re.compile(
    rf"<{_NS}invoke\s+name\s*=\s*[\"']([^\"']+)[\"']\s*>(.*?)(?:</{_NS}invoke>|(?=<{_NS}invoke\b)|\Z)",
    re.S,
)
_PARAM_RE = re.compile(
    rf"<{_NS}parameter\s+name\s*=\s*[\"']([^\"']+)[\"']\s*>(.*?)(?:</{_NS}parameter>|\Z)",
    re.S,
)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|(?=<tool_call>)|\Z)", re.S)
_ACTION_RE = re.compile(
    r"^[ \t]*Action[ \t]*:[ \t]*`?([A-Za-z_][\w.]*)`?[ \t]*$"
    r"(?:\s*^[ \t]*Action[ \t]*Input[ \t]*:(.*?))?"
    r"(?=\s*^[ \t]*(?:Observation|Thought|Action)[ \t]*:|\s*\Z)",
    re.S | re.M,
)
_CODE_MARKER_RE = re.compile(r"^[ \t]*Code[ \t]*:[ \t]*$", re.M)


@dataclass
class ExtractionResult:
    """Code found in a response plus feedback for the LLM.

    `code` is empty when nothing valid was found. `warnings` are messages the
    agent loop shows to the LLM: no code block found, block was malformed but
    interpreted anyway (and how). Silent failures are not allowed.
    """
    code: str = ""
    source_format: str = ""  # "python_block" | "xml" | "hermes_json" | "react" | "bare_code"
    warnings: List[str] = field(default_factory=list)


@dataclass
class _Call:
    name: str
    args: List[Any] = field(default_factory=list)
    kwargs: Dict[str, Any] = field(default_factory=dict)


def extract_code(response_text: str, known_tools: Optional[Collection[str]] = None) -> ExtractionResult:
    """Extract code from the response.

    Formats to support:
      (a) ```python ... ``` <end_code>      (primary)
      (b) XML <invoke name="..."><parameter>...
      (c) <tool_call>{"name": ..., "arguments": {...}}</tool_call>
      (d) ReAct "Action: tool / Action Input: {...}"
    Non-Python formats are converted to equivalent Python calls,
    e.g. result = read_file(filepath="/testbed/file.py").

    `known_tools` (names available in the sandbox) only sharpens the feedback:
    a call to an unknown name is still produced, and flagged.
    """
    text = _THINK_RE.sub("", response_text or "")

    fallback: Optional[ExtractionResult] = None
    for parser in (_from_fenced_blocks, _from_xml, _from_hermes, _from_react, _from_bare_code):
        result = parser(text, known_tools)
        if result is None:
            continue
        if result.code.strip():
            return result
        fallback = fallback or result  # recognised but unusable: keep its specific feedback
    if fallback is not None:
        return fallback

    message = "No valid code block was found in your reply, so nothing was executed."
    other = sorted({lang for lang, body, _ in _fenced_blocks(text) if lang and body.strip()})
    if other:
        message += f" Only Python is executed; your ```{'/'.join(other)} block was ignored."
    return ExtractionResult(warnings=[f"{message} {FORMAT_HINT}"])


# -- (a) fenced Python ---------------------------------------------------------

def _fenced_blocks(text: str) -> List[Tuple[str, str, bool]]:
    """All ``` blocks as (language, body, closed)."""
    blocks: List[Tuple[str, str, bool]] = []
    pos = 0
    while True:
        start = text.find("```", pos)
        if start < 0:
            return blocks
        line_end = text.find("\n", start)
        if line_end < 0:  # opening fence on the very last line
            blocks.append((text[start + 3:].strip().lower(), "", False))
            return blocks
        lang = text[start + 3:line_end].strip().split(" ")[0].lower()
        end = text.find("```", line_end + 1)
        if end < 0:
            blocks.append((lang, text[line_end + 1:], False))
            return blocks
        blocks.append((lang, text[line_end + 1:end], True))
        pos = end + 3


def _from_fenced_blocks(text: str, _known: Optional[Collection[str]]) -> Optional[ExtractionResult]:
    blocks = _fenced_blocks(text)
    tagged = [b for b in blocks if b[0] in PYTHON_LANGS]
    warnings: List[str] = []
    if not tagged:
        untagged = [b for b in blocks if b[0] == "" and b[1].strip()]
        if not untagged:
            return None
        tagged = untagged
        warnings.append("Your code block had no language tag; it was run as Python. Tag it ```python.")

    bodies = [body.replace(END_CODE, "").strip("\n") for _, body, _ in tagged]
    bodies = [b for b in bodies if b.strip()]
    if not bodies:
        return None
    if len(bodies) > 1:
        warnings.append(f"Your reply had {len(bodies)} code blocks; they were run in order as one program. "
                        "Use a single block per step.")
    if not tagged[-1][2]:
        warnings.append("Your last code block was not closed with ```; everything after the opening fence "
                        "was taken as code (the reply may have been cut by the output token limit).")
    else:
        tail = text[text.rfind("```") + 3:]
        if re.search(r"^\s*Observation\s*:", tail, re.M):
            warnings.append("Text after your code block, including an 'Observation:' you wrote yourself, "
                            "was ignored. Only the sandbox produces observations: stop after the code.")
    return ExtractionResult(code="\n\n".join(bodies), source_format="python_block", warnings=warnings)


# -- (b) XML tool calls ----------------------------------------------------------

def _from_xml(text: str, known: Optional[Collection[str]]) -> Optional[ExtractionResult]:
    calls = []
    for name, inner in _INVOKE_RE.findall(text):
        params = {key: _coerce(value) for key, value in _PARAM_RE.findall(inner)}
        calls.append(_Call(name.strip(), kwargs=params))
    if not calls:
        return None
    return _calls_to_result(calls, "xml", "XML <invoke> tool call", known, [])


# -- (c) Hermes JSON tool calls -------------------------------------------------------

def _from_hermes(text: str, known: Optional[Collection[str]]) -> Optional[ExtractionResult]:
    payloads = _TOOL_CALL_RE.findall(text)
    if not payloads:
        return None
    calls: List[_Call] = []
    warnings: List[str] = []
    for raw in payloads:
        value, note = _parse_structured(raw)
        if note:
            warnings.append(f"A <tool_call> payload {note}.")
        if not isinstance(value, dict) or not isinstance(value.get("name"), str):
            warnings.append('A <tool_call> was skipped: expected {"name": "...", "arguments": {...}}.')
            continue
        arguments = value.get("arguments", value.get("parameters", value.get("args", {})))
        if isinstance(arguments, str):  # OpenAI style: arguments is itself a JSON string
            arguments, note = _parse_structured(arguments)
            if note:
                warnings.append(f"The arguments of a <tool_call> {note}.")
        call = _Call(value["name"])
        if isinstance(arguments, dict):
            call.kwargs = arguments
        elif isinstance(arguments, list):
            call.args = arguments
        elif arguments is not None:
            call.args = [arguments]
        calls.append(call)
    if not calls:
        return ExtractionResult(warnings=warnings + [f"No usable tool call was found, so nothing was executed. {FORMAT_HINT}"])
    return _calls_to_result(calls, "hermes_json", "<tool_call> JSON", known, warnings)


# -- (d) ReAct ----------------------------------------------------------------------

def _from_react(text: str, known: Optional[Collection[str]]) -> Optional[ExtractionResult]:
    matches = _ACTION_RE.findall(text)
    if not matches:
        return None
    calls: List[_Call] = []
    warnings: List[str] = []
    for name, raw_input in matches:
        raw = _strip_fences(raw_input or "").strip()
        call = _Call(name)
        if raw:
            value, note = _parse_structured(raw)
            if note and raw[:1] in "{[":
                warnings.append(f"The 'Action Input' of {name} {note}.")
            if note and raw[:1] not in "{[":
                value = raw.strip("'\"")  # plain text input: a single string argument
            if isinstance(value, dict):
                call.kwargs = value
            else:
                call.args = [value]
        calls.append(call)
    return _calls_to_result(calls, "react", "ReAct 'Action:'", known, warnings)


# -- fallback: unfenced code -----------------------------------------------------------

def _from_bare_code(text: str, _known: Optional[Collection[str]]) -> Optional[ExtractionResult]:
    marker = None
    for marker in _CODE_MARKER_RE.finditer(text):
        pass
    candidate = (text[marker.end():] if marker else text).replace(END_CODE, "").strip()
    if not candidate:
        return None
    try:
        tree = ast.parse(candidate)
    except SyntaxError:
        return None
    meaningful = (ast.Call, ast.FunctionDef, ast.ClassDef, ast.Assign, ast.Import, ast.ImportFrom)
    if not any(isinstance(node, meaningful) for node in ast.walk(tree)):
        return None  # e.g. a lone word that happens to be a valid name
    where = "after 'Code:'" if marker else "of your reply"
    return ExtractionResult(
        code=candidate, source_format="bare_code",
        warnings=[f"No fenced code block was found; the text {where} parses as Python and was run as code. "
                  "Wrap code in ```python ... ```."],
    )


# -- helpers --------------------------------------------------------------------------

def _calls_to_result(calls: List[_Call], fmt: str, label: str,
                     known: Optional[Collection[str]], warnings: List[str]) -> ExtractionResult:
    lines: List[str] = []
    names: List[str] = []
    for call in calls:
        code, note = _call_to_python(call, known)
        if note:
            warnings.append(note)
        if code:
            lines.append(code)
            names.append(call.name)
    if not lines:
        return ExtractionResult(warnings=warnings + [f"No usable tool call was found, so nothing was executed. {FORMAT_HINT}"])
    warnings.insert(0, f"Your {label} ({', '.join(names)}) was converted to Python and executed. "
                       "A ```python block is the preferred format.")
    return ExtractionResult(code="\n".join(lines), source_format=fmt, warnings=warnings)


def _call_to_python(call: _Call, known: Optional[Collection[str]]) -> Tuple[str, Optional[str]]:
    """Python source for one tool call, plus an optional note for the LLM."""
    name, note = call.name, None
    if "." in name:  # e.g. "functions.run_tests"
        name = name.rsplit(".", 1)[-1]
        note = f"Tool name '{call.name}' was read as '{name}'."
    if not name.isidentifier() or keyword.iskeyword(name):
        return "", f"'{call.name}' is not a valid function name; that call was skipped."

    values = list(call.args) + list(call.kwargs.values())
    is_tool = known is not None and name in known
    if name.lower() in PYTHON_TOOL_NAMES and not is_tool and len(values) == 1 and isinstance(values[0], str):
        return _strip_fences(values[0]).strip("\n"), note  # "run this code" pseudo-tool

    if name == "final_answer" and not call.args and len(call.kwargs) == 1:
        return f"final_answer({values[0]!r})", note

    if known is not None and name != "final_answer" and not is_tool:
        unknown = f"'{name}' is not an available tool (available: {', '.join(sorted(known)) or 'none'})."
        note = f"{note} {unknown}" if note else unknown

    params = [repr(a) for a in call.args]
    odd: Dict[str, Any] = {}
    for key, value in call.kwargs.items():
        if isinstance(key, str) and key.isidentifier() and not keyword.iskeyword(key):
            params.append(f"{key}={value!r}")
        else:
            odd[str(key)] = value
    if odd:
        params.append(f"**{odd!r}")
    expr = f"{name}({', '.join(params)})"
    if name == "final_answer":
        return expr, note
    return f"result = {expr}\nprint(result)", note


def _coerce(value: str) -> Any:
    """XML parameter text -> Python value: JSON scalars/containers when they look like one."""
    stripped = value.strip()
    if stripped[:1] in ("[", "{") or stripped in ("true", "false", "null") \
            or re.fullmatch(r"-?\d+(\.\d+)?", stripped):
        try:
            return json.loads(stripped)
        except ValueError:
            pass
    return stripped


def _parse_structured(raw: str) -> Tuple[Any, Optional[str]]:
    """Parse JSON leniently. Returns (value, note); note says what was repaired or failed."""
    raw = raw.strip()
    start = min((i for i in (raw.find("{"), raw.find("[")) if i >= 0), default=-1)
    if start >= 0:
        try:
            value, end = json.JSONDecoder().raw_decode(raw[start:])
            junk = raw[:start].strip() or raw[start + end:].strip()
            return value, ("had extra text around the JSON, which was ignored" if junk else None)
        except ValueError:
            pass
        try:
            return ast.literal_eval(raw[start:]), "was not valid JSON and was read as a Python literal"
        except (ValueError, SyntaxError):
            pass
    try:
        return json.loads(raw), None
    except ValueError:
        return raw, "could not be parsed as JSON"


def _strip_fences(text: str) -> str:
    """Remove a ```lang ... ``` wrapper around a value, if there is one."""
    blocks = _fenced_blocks(text)
    return blocks[0][1] if blocks else text
