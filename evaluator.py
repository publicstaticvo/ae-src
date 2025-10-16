import ast
import time
import json
import copy
import regex
import openai
import random
import tempfile
import subprocess
from typing import Any
from pathlib import Path
from absl import logging
from collections.abc import Collection, Mapping, Iterator, MutableSet, Sequence
from code_manipulation import Program, Function
from programs_database import ProgramsDatabase
from prompt import system_prompt, system_prompt_llm
python_code_pattern = regex.compile(r"```python(.*?)```", regex.DOTALL)


class _FunctionLineVisitor(ast.NodeVisitor):
    """Visitor that finds the last line number of a function with a given name."""

    def __init__(self, target_function_name: str) -> None:
        self._target_function_name: str = target_function_name
        self._body_start_line: int | None = None
        self._function_end_line: int | None = None

    def visit_FunctionDef(self, node: Any) -> None:    # pylint: disable=invalid-name
        """Collects the end line number of the target function."""
        if node.name == self._target_function_name:
            self._function_end_line = node.end_lineno
        self._body_start_line = node.body[0].lineno - 1
        if isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Str):
            self._body_start_line = node.body[1].lineno - 1 if len(node.body) > 1 else self._function_end_line
        self.generic_visit(node)

    @property
    def body_start_line(self) -> int:
        """Line number of the final line of function `target_function_name`."""
        assert self._body_start_line is not None
        return self._body_start_line

    @property
    def function_end_line(self) -> int:
        """Line number of the final line of function `target_function_name`."""
        assert self._function_end_line is not None    # Check internal correctness.
        return self._function_end_line


def _trim_function_body(code: str, function_to_evolve: str) -> str:
    """Extracts the body of the generated function, trimming anything after it."""
    if not code:
        return ''
    # code = f'def fake_function_header():\n{generated_code}'
    tree = None
    # We keep trying and deleting code from the end until the parser succeeds.
    while tree is None:
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            code = '\n'.join(code.splitlines()[:e.lineno - 1])
    if not code:
        # Nothing could be saved from `generated_code`
        return ''

    visitor = _FunctionLineVisitor(function_to_evolve)
    visitor.visit(tree)
    body_lines = code.splitlines()[visitor.body_start_line:visitor.function_end_line]
    return '\n'.join(body_lines) + '\n\n'


def sample_to_program(generated_code, template, function_to_evolve):
    """Returns the compiled generated function and the full runnable program."""
    body = _trim_function_body(generated_code, function_to_evolve)
    program = copy.deepcopy(template)
    evolved_function = program.get_function(function_to_evolve)
    evolved_function.body = body
    if not evolved_function.docstring:
        evolved_function.docstring = """
        This function judges whether a webpage content contains valuable subject knowledge and is suitable for subject knowledge training.

        Arguments:
            @param content: the webpage content to judge. Already processed by haruka_parser.
            @param url: the url link of the webpage content.

        Returns:
            A boolean (True / False), representing whether the content is valuable for subject knowledge training.
        """
    return evolved_function, str(program)


def sandbox_run(program: str, function_to_run: str, test_input: str, timeout_seconds: int) -> tuple[Any, bool]:
    """使用子进程安全执行代码"""
    try:
        # 创建临时文件
        with tempfile.NamedTemporaryFile(mode='w+', suffix='.py', delete=True) as f:
            # 添加测试代码
            full_code = f"""
{program}

if __name__ == '__main__':
    import json
    import sys
    input_data = sys.argv[1]
    result = {function_to_run}(input_data)
    print(json.dumps(result))
            """
            f.write(full_code)
            f.flush()
            
            result = subprocess.run(
                ['python3', f.name, test_input],
                timeout=timeout_seconds,
                capture_output=True,
                text=True
            )
            
            if result.returncode == 0: return json.loads(result.stdout), True
            return f"Return code: {result.returncode}\n{result.stderr}", False
            
    except subprocess.TimeoutExpired:
        return "subprocess.TimeoutExpired", False
    except Exception as e:
        return f"Execution error: {str(e)}", False


def draw_sample_and_evaluate(system_params, error_samples, template, function_to_run, function_to_evolve, input_params, 
                             timeout_seconds, model, use_llm, generation_config, errors=None, retry=5):
    client = openai.OpenAI(base_url=generation_config.openai_base_url, api_key=generation_config.openai_api_key)
    prompt = system_prompt_llm if use_llm else system_prompt
    messages = [{"role": "user", "content": prompt.format(**system_params)}]
    sample = ""
    while retry > 0:
        try:
            response = client.chat.completions.create(model=model, messages=messages, **generation_config.sampling_params)
            if generation_config.sampling_params["stream"]:
                full_response = []
                for chunk in response:
                    delta = chunk.choices[0].delta
                    if delta and delta.content: full_response.append(delta.content)
                response = ''.join(full_response)
            else:
                response = response.choices[0].message.content
                print(f"response {retry}", response)
            if "</think>" in response: response = response[response.index("</think>") + 8:]
            code = python_code_pattern.findall(response)
            if code: sample = code[0].strip()
        except Exception as e: 
            print(f"retry {retry} reason {e}")
            time.sleep(random.randint(10, 50))
        retry -= 1
    if not sample: return
    # evaluate
    new_function, program = sample_to_program(sample, template, function_to_evolve)
    test_results, ok = sandbox_run(program, function_to_run, input_params, timeout_seconds)
    return new_function, test_results, ok
