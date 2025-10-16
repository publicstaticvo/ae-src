import os
import time
import tqdm
import pickle
import datetime
import multiprocessing

from queue import Empty
from absl import logging
from functools import partial
from evaluator import draw_sample_and_evaluate
from prompt import examples
from error_sampling import enable_error_sampling


def run_island_manager(manager_idx, manager, request_queue, response_queue):
    """独立进程运行的岛屿管理器主循环"""
    while True:
        try:
            # 非阻塞获取请求，避免无限等待
            if not request_queue.empty():
                request = request_queue.get(timeout=0.5)
                
                if request['type'] == 'get_prompt':
                    # 处理获取提示请求
                    code, island_id, scores_per_test = manager.get_prompt()
                    response_queue.put({
                        'type': 'prompt_response',
                        'code': code,
                        'island_id': island_id,
                        'scores_per_test': scores_per_test
                    })
                    
                elif request['type'] == 'register_program':
                    # 处理程序注册请求
                    program = pickle.loads(request['program'])
                    with manager._global_state.lock:
                        manager.register_program(
                            program,
                            request['island_id'],
                            request['scores_per_test'],
                            request['is_main_process']
                        )
                    response_queue.put({'type': 'registration_ack'})
                    
                elif request['type'] == 'get_stat':
                    # 处理程序注册请求
                    # with manager._global_state.lock: 
                    stat = manager.get_stat()
                    response_queue.put({'type': 'stat_response', 'stat': stat})
                    
                elif request['type'] == 'shutdown': break
                    
        except Empty: continue  # 无请求时继续循环
        except Exception as e:
            logging.error(f"Island manager {manager_idx} error: {str(e)}")
            response_queue.put({'type': 'error', 'message': str(e)})
            break

    logging.info(f"Island manager {manager_idx} shutting down")


def run_sampler(sampler_idx, config, template, function_to_evolve, function_to_run, request_queues, response_queues):
    """独立运行的采样器主循环"""
    # 为每个metric创建到对应manager的通信通道
    manager_channels = {
        metric: {
            'request': request_queues[metric],
            'response': response_queues[metric]
        }
        for metric in config.programs_database.num_islands_per_metric
    }
    
    # 随机选择一个metric开始
    metrics = list(manager_channels.keys())
    current_metric = metrics[sampler_idx % len(metrics)]
    channel = manager_channels[current_metric]
    output_file = os.path.join(config.output_path, f"{datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}-rN{sampler_idx}.txt")

    sample_and_evaluate = partial(draw_sample_and_evaluate, 
                                  template=template, 
                                  function_to_run=function_to_run, 
                                  function_to_evolve=function_to_evolve, 
                                  input_params=config.input_path, 
                                  timeout_seconds=config.timeout_seconds, 
                                  model=config.generation.model,
                                  use_llm=config.specification.use_llm,
                                  generation_config=config.generation)
    
    it = tqdm.trange(config.num_iters) if sampler_idx == 0 else range(config.num_iters)
    for i in it:  # 保持与原采样循环一致
        try:
            # 1. 获取提示
            t = time.time()
            state = "get_prompt"
            channel['request'].put({'type': 'get_prompt'})
            response = channel['response'].get()
            
            if response['type'] != 'prompt_response':
                if response['type'] == "error":
                    logging.error(f"Sampler {sampler_idx} received error: {response['message']}")
                else:
                    logging.error(str(response))
                continue
            state = "get_prompt_done"
                
            code = response['code']
            island_id = response['island_id']
            scores_per_test = response['scores_per_test']

            # error_sampling
            error_sampling = False
            if config.error_sampling:
                error_samples, ok = enable_error_sampling(template, function_to_run, config.input_path, config.timeout_seconds)
                error_sampling = (ok and isinstance(error_samples, list))
            if not error_sampling:
                error_samples = []
            
            # 2. 生成样本
            state = "get_samples"
            with multiprocessing.Pool(processes=config.samples_per_prompt) as pool:
                system_params = {
                    "function": code,
                    "results": "  ".join(f"{k}: {v}" for k, v in scores_per_test.items()),
                    "example_instruct": examples if config.specification.list_examples else "",
                }
                pending_samples = [
                    pool.apply_async(sample_and_evaluate, (system_params, error_samples))
                    for _ in range(config.samples_per_prompt)
                ]
                
                # 3. 评估样本
                with open(output_file, 'a+') as f:
                    f.write(f"=====Loop {i + 1}=====\n")
                    for j, sample_future in enumerate(pending_samples):
                        try:
                            sample = sample_future.get()
                            if len(sample) != 3: continue
                            if sampler_idx == 0: print(f"run.time.time {time.time() - t}")
                            new_function, results, ok = sample
                            
                            if ok and results:
                                state = "register_program"
                                # 4. 注册新程序 (回到原始metric的manager)
                                original_channel = manager_channels[current_metric]
                                original_channel['request'].put({
                                    'type': 'register_program',
                                    'program': pickle.dumps(new_function),
                                    'island_id': island_id,
                                    'scores_per_test': results,
                                    'is_main_process': sampler_idx == 0
                                })
                                # 等待确认
                                original_channel['response'].get()
                                state = "register_program_done"
                                f.write(f"Code {j + 1}:\n{new_function}\nResults:\n{results}\nRegister to island {island_id} in manager {current_metric}\n")
                            else:
                                f.write(f"Code {j + 1}:\n{new_function}\nResults:\n{results}\nDo not register to island {island_id} in manager {current_metric}\n")
                                
                        except (TimeoutError, Exception) as e:
                            f.write(f"Code {j + 1} Results:\n{str(e)}\n")

                    if sampler_idx == 0 and i % config.steps_per_print == (config.steps_per_print - 1):
                        state = "get_stat"
                        f.write(f"=====Loop End Stat Start=====\n")
                        for channel in manager_channels.values():
                            channel['request'].put({'type': 'get_stat'})
                        for metric, channel in manager_channels.items():
                            try:
                                stat = channel['response'].get()
                                f.write(stat['stat'])
                            except (TimeoutError, Exception) as e:
                                f.write(f"Dpse not get stats ffor {metric}: {str(e)}\n")
                        state = "get_stat_done"
            if sampler_idx == 0: print(f"{state} time.time {time.time() - t}")
            
            # 随机切换metric以平衡负载
            # current_metric = np.random.choice(list(manager_channels.keys()))
            # channel = manager_channels[current_metric]
        
        except Empty:
            continue
                
        except Exception as e:
            logging.error(f"Sampler {sampler_idx} main loop error @ {state}: {type(e)} {str(e)}")
            raise
            break

    # 清理
    if sampler_idx == 0:
        for metric, chan in manager_channels.items():
            chan['request'].put({'type': 'shutdown'})
    logging.info(f"Sampler {sampler_idx} completed")
