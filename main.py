import time
import tqdm
import argparse
import datetime
import multiprocessing
from evaluator import sandbox_run
from programs_database import ProgramsDatabase
from parallel import run_sampler, run_island_manager
from code_manipulation import yield_decorated, text_to_program
from prompt import specification_template, specification_template_llm
from config import Config, ProgramsDatabaseConfig, GenerationConfig, SpecificationConfig


def _extract_function_names(specification: str) -> tuple[str, str]:
    """Returns the name of the function to evolve and of the function to run."""
    run_functions = list(yield_decorated(specification, 'funsearch', 'run'))
    if len(run_functions) != 1: raise ValueError('Expected 1 function decorated with `@funsearch.run`.')
    evolve_functions = list(yield_decorated(specification, 'funsearch', 'evolve'))
    if len(evolve_functions) != 1: raise ValueError('Expected 1 function decorated with `@funsearch.evolve`.')
    return evolve_functions[0], run_functions[0]


def get_specification(config):
    if config.specification.use_llm: 
        return specification_template_llm.format(base_url=config.generation.openai_base_url, api_key=config.generation.openai_api_key, 
                                                 model=config.generation.model) 
    return specification_template


def main(config):
    specification = get_specification(config)

    function_to_evolve, function_to_run = _extract_function_names(specification)
    specification = "\n".join(x for x in specification.splitlines() if not (x and x[0] == "@"))

    template = text_to_program(specification)
    database = ProgramsDatabase(config.programs_database, template, function_to_evolve)

    initial = template.get_function(function_to_evolve)
    # print("initial_code\n", initial)
    # test_results, ok = sandbox_run(template, function_to_run, config.input_path, config.timeout_seconds)
    # assert ok, test_results
    test_results = {'Accuracy': 0.42900000000000005, 'F1': 0.26322580645161286, 'Precision': 0.3469387755102041, 'Recall': 0.21205821205821207}
    database.register_program(initial, None, test_results)
    print("initial_result", test_results)
    
    # 启动岛屿管理器进程
    island_procs = []
    for metric, island_mgr in database._island_managers.items():
        p = multiprocessing.Process(
            target=run_island_manager,
            args=(metric, island_mgr, database._request_queues[metric], database._response_queues[metric])
        )
        p.start()
        island_procs.append(p)
    
    # 启动采样器进程
    sampler_procs = []
    for i in range(config.num_samplers):
        p = multiprocessing.Process(
            target=run_sampler,
            args=(i, config, template, function_to_evolve, function_to_run, 
                  database._request_queues, database._response_queues)
        )
        p.start()
        sampler_procs.append(p)
    
    # 等待采样器完成
    for p in sampler_procs:
        p.join(timeout=2 * 86400)
        if p.is_alive():
            p.terminate()
    
    # 关闭岛屿管理器
    for metric in database._island_managers:
        database._request_queues[metric].put({'type': 'shutdown'})
    
    for p in island_procs:
        p.join(timeout=60)
        if p.is_alive():
            p.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--api_key', type=str, default="kJ8N1Zl4yc0IYVN1KBGVjaQ9vNTTP2ELYSASUdjyFXASGkGq6YLw2BEtroz7MQ2W")
    parser.add_argument('--base_url', type=str, default="https://api.zhipuai-infra.cn/v1")
    parser.add_argument("--error_sampling", action="store_true")
    parser.add_argument('--max_tokens', type=int, default=0)
    parser.add_argument('--metrics', nargs="*", default=['Accuracy', 'F1', 'Recall', '1P3R'])
    parser.add_argument("--list_examples", action="store_true")
    parser.add_argument('--log_dir', type=str, default="../evoluted-llm")
    parser.add_argument('--model', type=str, default="public-qwen3-32b")
    parser.add_argument('--n_samplers', type=int, default=1)
    parser.add_argument('--num_islands_per_metric', nargs="*", default=['4'])
    parser.add_argument('--num_iters', type=int, default=1000)
    parser.add_argument('--reset_period', type=int, default=28800)
    parser.add_argument('--steps_per_print', type=int, default=10)
    parser.add_argument("--stream_request", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument('--test_input', type=str, default="/cloud/data/science/yts/ae/abstract-mini.txt")
    parser.add_argument("--use_llm", action="store_true")
    args = parser.parse_args()
    if len(args.num_islands_per_metric) == 1:
        n = int(args.num_islands_per_metric[0])
        metrics = {m: n for m in args.metrics}
    else:
        metrics = {m: int(n) for m, n in zip(args.metrics, args.num_islands_per_metric)}
    config = Config(
        programs_database=ProgramsDatabaseConfig(
            num_islands_per_metric=metrics,
            cluster_sampling_temperature_period=30000,
            reset_period=args.reset_period
        ),
        generation=GenerationConfig(
            openai_base_url=args.base_url,
            openai_api_key=args.api_key,
            sampling_params={
                "temperature": args.temperature,
                "max_tokens": 16384,
                "top_p": 0.95,
                "frequency_penalty": 0.2,
                "presence_penalty": 0.1,
                "stream": args.stream_request
            },
            model=args.model
        ),
        specification=SpecificationConfig(
            use_llm=args.use_llm,
            list_examples=args.list_examples
        ),
        num_iters=args.num_iters,
        num_samplers=args.n_samplers,
        steps_per_print=args.steps_per_print,
        input_path=args.test_input,
        output_path=args.log_dir,
        timeout_seconds=3600,
        error_sampling=args.error_sampling
    )
    
    main(config)
