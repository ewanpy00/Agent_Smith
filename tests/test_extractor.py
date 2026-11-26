"""Code extraction: every supported format, and explicit feedback for every repair."""
from agent_smith.extraction.extractor import extract_code

TOOLS = {"run_tests", "read_file", "get_patch"}


def test_python_block_is_primary():
    r = extract_code("Thought: easy\nCode:\n```python\nx = 1\nprint(x)\n```")
    assert (r.code, r.source_format, r.warnings) == ("x = 1\nprint(x)", "python_block", [])


def test_end_code_marker_and_py_tag():
    r = extract_code("```py\nprint(1)\n```<end_code>")
    assert r.code == "print(1)" and not r.warnings


def test_unclosed_block_is_used_with_warning():
    r = extract_code("Thought: t\n```python\nprint(1)\n")
    assert r.code == "print(1)"
    assert "not closed" in r.warnings[0]


def test_several_blocks_run_in_order():
    r = extract_code("```python\na = 1\n```\nthen\n```python\nprint(a)\n```")
    assert r.code == "a = 1\n\nprint(a)"
    assert "2 code blocks" in r.warnings[0]


def test_hallucinated_observation_is_ignored_and_reported():
    r = extract_code("```python\nprint(2)\n```\nObservation: 2\nThought: done")
    assert r.code == "print(2)"
    assert any("Observation" in w for w in r.warnings)


def test_untagged_block_is_run_as_python():
    r = extract_code("```\nprint(3)\n```")
    assert r.code == "print(3)" and "no language tag" in r.warnings[0]


def test_reasoning_is_not_executed():
    r = extract_code("<think>```python\nprint('draft')\n```</think>\n```python\nprint('real')\n```")
    assert r.code == "print('real')"


def test_xml_invoke_becomes_python_call():
    text = ('<function_calls><invoke name="read_file">'
            '<parameter name="filepath">/testbed/a.py</parameter>'
            '<parameter name="start_line">10</parameter></invoke></function_calls>')
    r = extract_code(text, TOOLS)
    assert r.source_format == "xml"
    assert r.code == "result = read_file(filepath='/testbed/a.py', start_line=10)\nprint(result)"
    assert "converted to Python" in r.warnings[0]


def test_xml_python_pseudo_tool_runs_the_code():
    r = extract_code('<invoke name="python"><parameter name="code">print(4)</parameter></invoke>', TOOLS)
    assert r.code == "print(4)"


def test_hermes_tool_call_with_string_arguments():
    text = '<tool_call>{"name": "run_tests", "arguments": "{\\"code\\": \\"x=1\\", \\"test_list\\": []}"}</tool_call>'
    r = extract_code(text, TOOLS)
    assert r.source_format == "hermes_json"
    assert r.code == "result = run_tests(code='x=1', test_list=[])\nprint(result)"


def test_hermes_unclosed_because_of_stop_sequence():
    r = extract_code('<tool_call>{"name": "get_patch", "arguments": {}}', TOOLS)
    assert r.code == "result = get_patch()\nprint(result)"


def test_hermes_python_literal_is_repaired_with_warning():
    r = extract_code("<tool_call>{'name': 'get_patch', 'arguments': {}}</tool_call>", TOOLS)
    assert r.code.startswith("result = get_patch()")
    assert any("Python literal" in w for w in r.warnings)


def test_hermes_garbage_gives_feedback_not_code():
    r = extract_code("<tool_call>{name: run_tests}</tool_call>", TOOLS)
    assert r.code == ""
    assert any("skipped" in w for w in r.warnings)


def test_final_answer_call_is_positional():
    r = extract_code('<tool_call>{"name": "final_answer", "arguments": {"code": "def f(): pass"}}</tool_call>')
    assert r.code == "final_answer('def f(): pass')"


def test_react_with_json_input():
    r = extract_code('Thought: look\nAction: read_file\nAction Input: {"filepath": "a.py"}\nObservation:', TOOLS)
    assert r.source_format == "react"
    assert r.code == "result = read_file(filepath='a.py')\nprint(result)"


def test_react_with_plain_input_and_without_input():
    assert extract_code("Action: read_file\nAction Input: a.py", TOOLS).code.startswith("result = read_file('a.py')")
    assert extract_code("Action: get_patch\nThought: then finish", TOOLS).code.startswith("result = get_patch()")


def test_unknown_tool_is_flagged():
    r = extract_code('<tool_call>{"name": "delete_everything", "arguments": {}}</tool_call>', TOOLS)
    assert r.code.startswith("result = delete_everything()")
    assert any("not an available tool" in w for w in r.warnings)


def test_bare_code_after_code_marker():
    r = extract_code("Thought: done\nCode:\nfinal_answer('x')\n<end_code>")
    assert r.code == "final_answer('x')" and r.source_format == "bare_code"
    assert "No fenced code block" in r.warnings[0]


def test_no_code_explains_the_format():
    r = extract_code("I believe the answer is 42.")
    assert r.code == ""
    assert "No valid code block" in r.warnings[0] and "```python" in r.warnings[0]


def test_other_language_block_is_named():
    r = extract_code("```bash\nls\n```")
    assert r.code == "" and "```bash block was ignored" in r.warnings[0]
