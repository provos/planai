"""How LLM workers behave when the LLM provider fails.

These tests use a real LLMInterface with a stub client, so that the error
handling of llm_interface and the retry handling of planai are both exercised.
"""

from typing import List, Type

import pytest
from llm_interface import LLMInterface, errors

from planai import CachedLLMTaskWorker, Graph, LLMTaskWorker, Task

FAILURE = {"error": "the provider is down", "error_type": errors.SERVER}
SUCCESS = {"message": {"content": '{"result": "done"}'}}


class InputTask(Task):
    content: str


class OutputTask(Task):
    result: str


class StubClient:
    """Returns the given responses in order, then keeps repeating the last one."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = 0

    def chat(self, **kwargs):
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return response


class Worker(LLMTaskWorker):
    output_types: List[Type[Task]] = [OutputTask]
    llm_input_type: Type[Task] = InputTask
    prompt: str = "Process this"
    num_retries: int = 2


class CachedWorker(CachedLLMTaskWorker):
    output_types: List[Type[Task]] = [OutputTask]
    llm_input_type: Type[Task] = InputTask
    prompt: str = "Process this"
    num_retries: int = 2


@pytest.fixture
def make_worker(tmp_path):
    def _make(worker_class, client):
        llm = LLMInterface(
            client=client,
            log_dir=str(tmp_path / "logs"),
            use_cache=False,
            support_structured_outputs=True,
            max_retries=1,
            retry_delay=0,
        )
        kwargs = {}
        if worker_class is CachedWorker:
            kwargs["cache_dir"] = str(tmp_path / "cache")
        return worker_class(llm=llm, **kwargs)

    return _make


def run(worker):
    graph = Graph(name="Provider Failure")
    graph.add_workers(worker)
    graph.set_sink(worker, OutputTask)
    graph.run(
        initial_tasks=[(worker, InputTask(content="x"))],
        run_dashboard=False,
        display_terminal=False,
    )
    failed = graph.get_dispatcher().get_failed_tasks()
    return [task.result for task in graph.get_output_tasks()], failed


@pytest.mark.parametrize("worker_class", [Worker, CachedWorker])
def test_persistent_provider_failure_fails_task(make_worker, worker_class):
    client = StubClient(FAILURE)
    outputs, failed = run(make_worker(worker_class, client))

    assert outputs == []
    assert len(failed) == 1
    assert "the provider is down" in failed[0]["error"]
    # three attempts of the task, each with one retry inside llm_interface
    assert client.calls == 6


@pytest.mark.parametrize("worker_class", [Worker, CachedWorker])
def test_task_retry_after_provider_failure_succeeds(make_worker, worker_class):
    client = StubClient(FAILURE, FAILURE, SUCCESS)
    outputs, failed = run(make_worker(worker_class, client))

    assert outputs == ["done"]
    assert failed == []
    assert client.calls == 3


def test_provider_failure_is_not_cached(make_worker):
    outputs, failed = run(make_worker(CachedWorker, StubClient(FAILURE)))
    assert outputs == []
    assert len(failed) == 1

    # a later run asks the provider again, and only its answer is cached
    client = StubClient(SUCCESS)
    assert run(make_worker(CachedWorker, client)) == (["done"], [])
    assert client.calls == 1

    client = StubClient(FAILURE)
    assert run(make_worker(CachedWorker, client)) == (["done"], [])
    assert client.calls == 0
