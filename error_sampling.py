from code_manipulation import text_to_program, text_to_function
from evaluator import sandbox_run

softmax_function = text_to_function("""
def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    if not np.all(np.isfinite(logits)):
        non_finites = set(logits[~np.isfinite(logits)])
        raise ValueError(f'`logits` contains non-finite value(s): {{non_finites}}')
    if not np.issubdtype(logits.dtype, np.floating):
        logits = np.array(logits, dtype=np.float32)

    result = scipy.special.softmax(logits / temperature, axis=-1)
    index = np.argmax(result)
    result[index] = 1 - np.sum(result[0:index]) - np.sum(result[index+1:])
    return result
""")

sample_by_lengths_function = text_to_function("""
def sample_by_lengths(data, n_samples=1, temperature=1):
    lengths = -np.log([len(x['content']) for x in data])
    probability = _softmax(lengths, temperature)
    sampled_idx = np.random.choice(len(data), size=n_samples, p=probability)
    return [data[i] for i in sampled_idx.tolist()]
""")

process_function_for_error_sampling = """
def process_file(input_file):
    with multiprocessing.Pool(processes=16) as pool:
        pending_results = []
        with open(input_file) as f:
            for x in f:
                if not x.strip(): continue
                x = json.loads(x.strip())
                async_result = pool.apply_async(filter_single, (x['content'], x['url']))
                pending_results.append((x, async_result))
        fps, fns = [], []
        predict = [0, 0]
        for x, async_result in tqdm.tqdm(pending_results): 
            c = async_result.get()
            predict[int(c)] += 1
            if x['label'] and not c: fns.append(x)
            elif not x['label'] and c: fps.append(x)
    tp, fp, tn, fn = len(predict[1]) - len(false_positives), len(fps), len(predict[0]) - len(fns), len(fns)
    if (tp + fn) >= 2 * (tp + fp):
        sampled = sample_by_lengths(fps, 2)
    elif (tp + fp) >= 2 * (tp + fn):
        sampled = sample_by_lengths(fns, 2)
    else:
        sampled = [sample_by_lengths(fps, 1)[0], sample_by_lengths(fns, 1)[0]]
    return sampled
"""


def enable_error_sampling(template, function_to_run, input_params, timeout_seconds):
    template.functions.append(softmax_function)
    template.functions.append(sample_by_lengths_function)
    _, new_program = sample_to_program(process_function_for_error_sampling, template, "process_file")
    samples, ok = sandbox_run(new_program, function_to_run, input_params, timeout_seconds)
    return samples