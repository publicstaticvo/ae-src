import dataclasses
from typing import Any
from collections.abc import Mapping
    

@dataclasses.dataclass(frozen=True)
class ProgramsDatabaseConfig:
    """Configuration of a ProgramsDatabase.

    Attributes:
        num_islands: Number of islands to maintain as a diversity mechanism.
        reset_period: How often (in seconds) the weakest islands should be reset.
        cluster_sampling_temperature_init: Initial temperature for softmax sampling of clusters within an island.
        cluster_sampling_temperature_period: Period of linear decay of the cluster sampling temperature.
    """
    num_islands_per_metric: Mapping[str, int] = dataclasses.field(
        default_factory=lambda: {"Accuracy": 4, "F1": 4, "Precision": 4, "Recall": 2}
    )
    reset_period: int = 4 * 60 * 60
    cluster_sampling_temperature_init: float = 0.1
    cluster_sampling_temperature_period: int = 30000


@dataclasses.dataclass(frozen=True)
class GenerationConfig:
    model: str = ""
    openai_base_url: str = ""
    openai_api_key: str = ""
    sampling_params: Mapping[str, Any] = dataclasses.field(default_factory=lambda: {'temperature': 0.0, "max_tokens": 16384})


@dataclasses.dataclass(frozen=True)
class SpecificationConfig:
    use_llm: bool = False
    list_examples: bool = True


@dataclasses.dataclass(frozen=True)
class Config:
    """Configuration of a FunSearch experiment.

    Attributes:
        programs_database: Configuration of the evolutionary algorithm.
        num_samplers: Number of independent Samplers in the experiment. A value
                larger than 1 only has an effect when the samplers are able to execute
                in parallel, e.g. on different matchines of a distributed system.
        num_evaluators: Number of independent program Evaluators in the experiment.
                A value larger than 1 is only expected to be useful when the Evaluators
                can execute in parallel as part of a distributed system.
        samples_per_prompt: How many independently sampled program continuations to
                obtain for each prompt.
    """
    programs_database: ProgramsDatabaseConfig = dataclasses.field(default_factory=ProgramsDatabaseConfig)
    generation: GenerationConfig = dataclasses.field(default_factory=GenerationConfig)
    specification: SpecificationConfig = dataclasses.field(default_factory=SpecificationConfig)
    num_iters: int = 10000
    num_samplers: int = 15
    num_evaluators: int = 140
    samples_per_prompt: int = 4
    steps_per_print: int = 10
    input_path: str = ""
    output_path: str = ""
    timeout_seconds: int = 600,
    error_sampling: bool = False