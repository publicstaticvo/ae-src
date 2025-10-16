system_prompt = '''I want to filter off webpage content that contains useful graduate-level knowledge from massive randomly-crawled webpage contents. Below is my implementation of `filter_single(content, url)`:

```python
{function}
```

I evaluated its performance on a human-annotated test set, and here are the test results:
{results}

Please improve the function to improve the test results, better identify content that contains graduate-level knowledge while minimizing false positives. The improved function should:
1. Maintain the same function name (filter_single) and interface (input/output requirements)
2. Enhance the classification metrics by incorporating additional checks and filtering out useless webpages.
3. Keep all imports inside the function. Do not add any additional code outside the function.
{example_instruct}

Note: the input webpage content is already processed with haruka_parser. It is NOT html format so NO webpage parser is required here.

Return ONLY the improved function wrapped in ```python``` code blocks.'''

system_prompt_llm = '''I am mining webpage content that is useful for graduate or advanced undergraduate study from massive randomly-crawled webpage contents. I use a function `filter_single(content, url)` to judge whether a single webpage meet my requirements, and below is my implementation:

```python
{function}
```

I evaluated its performance on a human-annotated test set, and here are the test results:
{results}

Please improve the function to improve the test results, better identifying content that is useful for graduate or advanced undergraduate level study. The improved function should:
1. Maintain the same function name (filter_single) and interface (input/output requirements)
2. Enhance the classification metrics by incorporating additional checks and correctly filtering out useless webpages.
3. Calling LLM for more accurate classification is allowed. You can design prompt as you like. The interface `call_llm(system_prompt, user_prompt)` receives two strings `system_prompt` and `user_prompt` as input, where you should keep `user_prompt` as it is and modify `system_prompt` according to your demand.
```python
prompt = ...  # Design as you like. Incorporate `content` and `url`.
text = call_llm(prompt)  # Alternative, but keep as it is if you want to call it
```
where the function `call_llm` is written as:
```python
def call_llm(prompt: str) -> str:
    """
    This function send requests to the large language model and returns the text response. You should NOT modify anything inside this function.
    
    Arguments:
        @param prompt: the prompt you use to call the large language model.
        
    Returns:
        A string -- the response text of LLM, and empty if the request gets an error.
    """
    client = openai.OpenAI(base_url="...", api_key="...")
    messages = [{{"role": "user", "content": prompt}}]
    sampling_params = {{"temperature": 0.0, "max_tokens": 16384, "stream": True}}
    try:
        response = client.chat.completions.create(model="Qwen3-32B", messages=messages, **sampling_params)
        full_response = []
        for chunk in response:
            delta = chunk.choices[0].delta
            if delta and delta.content: full_response.append(delta.content)
        response = ''.join(full_response)
        return response
    except Exception as e: 
        return ""
``` 
4. Keep all imports inside the function. Do not add any additional code outside the function.
{example_instruct}

Note: 
1. The input webpage content is already processed with haruka_parser. It is NOT html format so NO webpage parser is required here.
2. You can call `call_llm` for zero, one or multiple times. Your goal is for more accurate classification.

Return ONLY the improved function wrapped in ```python``` code blocks.'''

examples = '''
Examples of useful pages:
- Wikipedia or other online encyclopedia pages, with detailed knowledge explanation.
- Full content (Introduction-Methodology-Experiment-Analysis-Conclusion) of academic papers, in mlutiple paragraphs.
- Books, lectures, blogs discussing graduate-level subject knowledge.
- In-depth discussion of subject problems, including key problem-solving skills.

Examples of useless pages:
- Boilerplate pages.
- Abstracts, introductions, references, or summaries of academic papers.
- Patent pages.
- User profile pages.
- News or advertisements.'''

specification_template = '''
import multiprocessing
import random
import scipy
import tqdm
import time
import json
import re
import urllib
import numpy as np
from urllib.parse import urlparse

@funsearch.run
def process_file(input_file):
    with multiprocessing.Pool(processes=16) as pool:
        pending_results = []
        total, tp, fp, fn = 0, 0, 0, 0
        with open(input_file) as f:
            for x in f:
                if not x.strip(): continue
                x = json.loads(x.strip())
                async_result = pool.apply_async(filter_single, (x['content'], x['url']))
                pending_results.append((x['label'], async_result))
        for label, async_result in tqdm.tqdm(pending_results): 
            c = async_result.get()
            total += 1
            if label and c: tp += 1
            elif label and not c: fn += 1
            elif not label and c: fp += 1
    P = 0 if tp + fp == 0 else (tp / (tp + fp))
    R = 0 if tp + fn == 0 else (tp / (tp + fn))
    f1 = 0 if tp == 0 else (2 * P * R / (P + R))
    acc = (fp + fn) / total
    return {"Accuracy": 1 - acc, "F1": f1, "Precision": P, "Recall": R}


@funsearch.evolve
def filter_single(content: str, url: str) -> bool:
    """
    This function judges whether a webpage content contains valuable subject knowledge and is suitable for subject knowledge training.
    
    Arguments:
        @param content: the webpage content to judge. Already processed by haruka_parser.
        @param url: the url link of the webpage content.
        
    Returns:
        A boolean (True / False), representing whether the content is valuable for subject knowledge training.
    """
    return random.random() < 0.5
'''

specification_template_llm = '''
import multiprocessing
import openai
import urllib
import random
import tqdm
import time
import json
import re
from urllib.parse import urlparse
client = openai.OpenAI(base_url="{base_url}", api_key="{api_key}")

@funsearch.run
def process_file(input_file):
    with multiprocessing.Pool(processes=32) as pool:
        pending_results = []
        total, tp, fp, fn = 0, 0, 0, 0
        with open(input_file) as f:
            for x in f:
                if not x.strip(): continue
                x = json.loads(x.strip())
                async_result = pool.apply_async(filter_single, (x['content'], x['url']))
                pending_results.append((x['label'], async_result))
        for label, async_result in tqdm.tqdm(pending_results): 
            c = async_result.get()
            total += 1
            if label and c: tp += 1
            elif label and not c: fn += 1
            elif not label and c: fp += 1
    P = 0 if tp + fp == 0 else (tp / (tp + fp))
    R = 0 if tp + fn == 0 else (tp / (tp + fn))
    f1 = 0 if tp == 0 else (2 * P * R / (P + R))
    acc = (fp + fn) / total
    return {{"Accuracy": 1 - acc, "F1": f1, "Precision": P, "Recall": R}}


@funsearch.evolve
def filter_single(content: str, url: str) -> bool:
    """
    This function judges whether a webpage content contains valuable subject knowledge and is suitable for subject knowledge training.
    
    Arguments:
        @param content: the webpage content to judge. Already processed by haruka_parser.
        @param url: the url link of the webpage content.
        
    Returns:
        A boolean (True / False), representing whether the content is valuable for subject knowledge training.
    """
    prompt = f"Please classify whether the given text content contains complete, detailed graduate-level knowledge. \\n\\n[Start of the url]\\n{{url}}\\n[End of the url]\\n\\n[Start of the content]\\n{{content}}\\n[End of the content]\\n\\nYou should choose one from \\"[[Yes]]\\" or \\"[[No]]\\" as your judgment."
    judgment_pattern = re.compile(r"\\[(yes|no)\\]", re.IGNORECASE)
    response = call_llm(prompt)
    if response:
        try:
            judgment = judgment_pattern.findall(response)
            if judgment: 
                return judgment[-1].lower() == "yes"
        except:
            pass
    return False


def call_llm(prompt, user=None) -> str:
    """
    This function calls the large language model.
    
    Arguments:
        @param prompt: the input prompt of LLM.
        
    Returns:
        A string -- the response text of LLM.
    """
    if user is not None:
        messages = [{{"role": "system", "content": prompt}} ,{{"role": "user", "content": user}}]
    else:
        messages = [{{"role": "user", "content": prompt}}]
    sampling_params = {{"temperature": 0.0, "max_tokens": 16384, "stream": True}}
    try:
        response = client.chat.completions.create(model="{model}", messages=messages, **sampling_params)
        full_response = []
        for chunk in response:
            delta = chunk.choices[0].delta
            if delta and delta.content: full_response.append(delta.content)
        response = ''.join(full_response)
        return response
    except Exception as e: 
        return ""
'''
