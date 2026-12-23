# test_llm_task.py

import hashlib
import unittest
from typing import List, Optional, Type
from unittest.mock import MagicMock, Mock, patch

from llm_interface import LLMInterface
from llm_interface.llm_tool import Tool as LLMToolInstance

from planai.llm_task import LLMTaskWorker
from planai.media_task import MediaTask
from planai.task import Task


class DummyTask(Task):
    content: str


class DummyOutputTask(Task):
    result: str


class TestLLMTaskWorker(unittest.TestCase):
    def setUp(self):
        self.llm = LLMInterface()  # type: ignore
        self.mock_client = Mock()
        self.llm.client = self.mock_client
        self.worker = LLMTaskWorker(
            llm=self.llm,
            prompt="Test prompt",
            output_types=[DummyOutputTask],
            tools=None,
        )

    def test_initialization(self):
        self.assertEqual(self.worker.prompt, "Test prompt")
        self.assertEqual(self.worker.output_types, [DummyOutputTask])
        self.assertFalse(self.worker.debug_mode)
        self.assertEqual(self.worker.debug_dir, "debug")

    @patch("planai.llm_task.Path")
    @patch("builtins.open")
    @patch("planai.llm_task.json.dump")
    def test_debug_mode(self, mock_json_dump, mock_open, mock_path):
        # Enable debug mode
        self.worker.debug_mode = True

        mock_open.return_value = MagicMock()

        # Prepare test data
        input_task = DummyTask(content="Test input")
        output_task = DummyOutputTask(result="Test output")
        valid_json_response = output_task.model_dump_json()
        self.llm._cached_chat = Mock(return_value=valid_json_response)

        # Call the method that triggers debug output
        with patch("planai.llm_task.LLMTaskWorker.publish_work") as mock_publish_work:
            with self.worker.work_buffer_context(input_task):
                self.worker._invoke_llm(input_task)

        mock_publish_work.assert_called_once()

        # Assert that the debug output was written
        mock_json_dump.assert_called_once()
        args, kwargs = mock_json_dump.call_args
        self.assertIn("input_task", args[0])
        self.assertIn("prompt_template", args[0])
        self.assertIn("response", args[0])

    def test_format_prompt(self):
        task = DummyTask(content="Test content")
        formatted_prompt = self.worker.format_prompt(task)
        self.assertEqual(formatted_prompt, self.worker.prompt)

    def test_pre_process(self):
        task = DummyTask(content="Test content")
        processed_task = self.worker.pre_process(task)
        self.assertEqual(processed_task, task)

    @patch("planai.llm_task.LLMTaskWorker.publish_work")
    def test_post_process(self, mock_publish_work):
        input_task = DummyTask(content="Test input")
        output_task = DummyOutputTask(result="Test output")

        self.worker.post_process(output_task, input_task)

        mock_publish_work.assert_called_once_with(
            task=output_task, input_task=input_task
        )

    @patch("planai.llm_task.LLMTaskWorker.publish_work")
    def test_post_process_with_none_response(self, mock_publish_work):
        input_task = DummyTask(content="Test input")

        with self.assertLogs(level="ERROR") as log:
            self.worker.post_process(None, input_task)

        self.assertIn("LLM did not return a valid response", log.output[0])
        mock_publish_work.assert_not_called()

    @patch("planai.llm_task.LLMTaskWorker.publish_work")
    def test_tools_passed_to_llm_interface(self, mock_publish_work):
        """Test that tools provided to LLMTaskWorker are passed to llm.generate_pydantic."""
        mock_tool = MagicMock(spec=LLMToolInstance)

        worker_with_tools = LLMTaskWorker(
            llm=self.llm,
            prompt="Test prompt for tools",
            output_types=[DummyOutputTask],
            tools=[mock_tool],
        )

        output_task_payload = DummyOutputTask(result="Tool test output")
        input_task = DummyTask(content="Tool test input")

        with patch.object(
            self.llm, "generate_pydantic", return_value=output_task_payload
        ) as mock_generate_pydantic:

            worker_with_tools.consume_work(input_task)

            mock_generate_pydantic.assert_called_once()
            call_args = mock_generate_pydantic.call_args

            self.assertIn("tools", call_args.kwargs)
            self.assertEqual(call_args.kwargs["tools"], [mock_tool])

            mock_publish_work.assert_called_once_with(
                task=output_task_payload, input_task=input_task
            )

    def test_get_tools_defaults_to_static_tools_field(self):
        mock_tool = MagicMock(spec=LLMToolInstance)
        worker = LLMTaskWorker(
            llm=self.llm,
            prompt="Test prompt",
            output_types=[DummyOutputTask],
            tools=[mock_tool],
        )
        task = DummyTask(content="content")
        self.assertEqual(worker.get_tools(task), [mock_tool])

    @patch("planai.llm_task.LLMTaskWorker.publish_work")
    def test_invoke_llm_uses_get_tools_hook(self, mock_publish_work):
        """_invoke_llm must call self.get_tools(task) rather than reading self.tools directly."""
        mock_tool = MagicMock(spec=LLMToolInstance)
        output_task_payload = DummyOutputTask(result="Tool test output")
        input_task = DummyTask(content="Tool test input")

        with patch.object(
            self.llm, "generate_pydantic", return_value=output_task_payload
        ) as mock_generate_pydantic:
            with patch(
                "planai.llm_task.LLMTaskWorker.get_tools", return_value=[mock_tool]
            ) as mock_get_tools:
                self.worker._invoke_llm(input_task)

                mock_get_tools.assert_called_once_with(input_task)
                call_args = mock_generate_pydantic.call_args
                self.assertEqual(call_args.kwargs["tools"], [mock_tool])

    @patch("planai.llm_task.LLMTaskWorker.publish_work")
    def test_invoke_llm_uses_get_system_prompt_hook(self, mock_publish_work):
        output_task_payload = DummyOutputTask(result="out")
        input_task = DummyTask(content="in")

        with patch.object(
            self.llm, "generate_pydantic", return_value=output_task_payload
        ) as mock_generate_pydantic:
            with patch(
                "planai.llm_task.LLMTaskWorker.get_system_prompt",
                return_value="per-task system prompt",
            ) as mock_hook:
                self.worker._invoke_llm(input_task)

                mock_hook.assert_called_once_with(input_task)
                self.assertEqual(
                    mock_generate_pydantic.call_args.kwargs["system"],
                    "per-task system prompt",
                )

    def test_cache_key_evaluates_the_system_prompt_hook_once(self):
        from planai.llm_task import CachedLLMTaskWorker

        class Worker(CachedLLMTaskWorker):
            output_types: list = [DummyOutputTask]
            calls: int = 0

            def get_system_prompt(self, task):
                self.calls += 1
                return "per task"

        import tempfile

        with tempfile.TemporaryDirectory() as cache_dir:
            worker = Worker(llm=self.llm, prompt="p", cache_dir=cache_dir)
            key = worker._get_cache_key(DummyTask(content="x"))
        self.assertEqual(worker.calls, 1)
        self.assertTrue(key)

    def test_cache_key_includes_effort_only_when_set(self):
        import tempfile

        from planai.cached_task import CachedTaskWorker
        from planai.llm_task import CachedLLMTaskWorker

        class Worker(CachedLLMTaskWorker):
            output_types: list = [DummyOutputTask]

        task = DummyTask(content="x")
        llm = Mock(spec=LLMInterface)
        llm.model_name = "model"
        llm.support_structured_outputs = True
        llm.generate_full_prompt.return_value = "full prompt"

        with tempfile.TemporaryDirectory() as cache_dir:
            worker = Worker(llm=llm, prompt="p", cache_dir=cache_dir)

            def key(effort):
                llm.effort = effort
                return worker._get_cache_key(task)

            # the key as it was before effort existed: no attribute at all
            without_effort = hashlib.sha1(
                (
                    CachedTaskWorker._get_cache_key(worker, task)
                    + f" - {worker.system_prompt} - full prompt - model"
                ).encode()
            ).hexdigest()
            self.assertEqual(worker._get_cache_key(task), without_effort)

            # anything that is not a non-empty string leaves the key alone
            for effort in (None, "", Mock()):
                self.assertEqual(key(effort), without_effort)

            self.assertNotEqual(key("low"), without_effort)
            self.assertNotEqual(key("low"), key("high"))

    def test_get_system_prompt_defaults_to_the_field(self):
        self.assertEqual(
            self.worker.get_system_prompt(DummyTask(content="x")),
            self.worker.system_prompt,
        )

    @patch("planai.llm_task.LLMTaskWorker.publish_work")
    def test_max_tool_rounds_forwarded_only_with_tools(self, mock_publish_work):
        mock_tool = MagicMock(spec=LLMToolInstance)
        output_task_payload = DummyOutputTask(result="Tool test output")
        input_task = DummyTask(content="Tool test input")

        worker_with_tools = LLMTaskWorker(
            llm=self.llm,
            prompt="Test prompt",
            output_types=[DummyOutputTask],
            tools=[mock_tool],
            max_tool_rounds=7,
        )

        with patch.object(
            self.llm, "generate_pydantic", return_value=output_task_payload
        ) as mock_generate_pydantic:
            worker_with_tools._invoke_llm(input_task)
            call_args = mock_generate_pydantic.call_args
            self.assertEqual(call_args.kwargs["max_tool_rounds"], 7)

        # Without tools, max_tool_rounds must not be forwarded even if set.
        worker_without_tools = LLMTaskWorker(
            llm=self.llm,
            prompt="Test prompt",
            output_types=[DummyOutputTask],
            tools=None,
            max_tool_rounds=7,
        )
        with patch.object(
            self.llm, "generate_pydantic", return_value=output_task_payload
        ) as mock_generate_pydantic:
            worker_without_tools._invoke_llm(input_task)
            call_args = mock_generate_pydantic.call_args
            self.assertNotIn("max_tool_rounds", call_args.kwargs)

    @patch("planai.llm_task.LLMTaskWorker.publish_work")
    def test_cache_salt_forwarded_only_when_hook_returns_value(self, mock_publish_work):
        mock_tool = MagicMock(spec=LLMToolInstance)
        output_task_payload = DummyOutputTask(result="Tool test output")
        input_task = DummyTask(content="Tool test input")

        worker_with_tools = LLMTaskWorker(
            llm=self.llm,
            prompt="Test prompt",
            output_types=[DummyOutputTask],
            tools=[mock_tool],
        )

        # default get_cache_salt returns None -> no cache_salt kwarg
        with patch.object(
            self.llm, "generate_pydantic", return_value=output_task_payload
        ) as mock_generate_pydantic:
            worker_with_tools._invoke_llm(input_task)
            self.assertNotIn("cache_salt", mock_generate_pydantic.call_args.kwargs)

        # overridden get_cache_salt returning a value -> forwarded
        with patch(
            "planai.llm_task.LLMTaskWorker.get_cache_salt", return_value="some-salt"
        ):
            with patch.object(
                self.llm, "generate_pydantic", return_value=output_task_payload
            ) as mock_generate_pydantic:
                worker_with_tools._invoke_llm(input_task)
                self.assertEqual(
                    mock_generate_pydantic.call_args.kwargs["cache_salt"],
                    "some-salt",
                )

    def test_invoke_llm(self):
        input_task = DummyTask(content="Test input")
        output_task = DummyOutputTask(result="Test output")
        self.llm.generate_pydantic = Mock(return_value=output_task)

        with patch("planai.llm_task.LLMTaskWorker.publish_work") as mock_publish_work:
            self.worker._invoke_llm(input_task)

        self.llm.generate_pydantic.assert_called_once()
        mock_publish_work.assert_called_once_with(
            task=output_task, input_task=input_task
        )

    def test_extra_validation(self):
        task = DummyOutputTask(result="Test output")
        input_task = DummyTask(content="Test input")
        result = self.worker.extra_validation(task, input_task)
        self.assertIsNone(result)

    def test_get_full_prompt(self):
        task = DummyTask(content="Test content")
        full_prompt = self.worker.get_full_prompt(task)
        self.assertIn(self.worker.prompt, full_prompt)

    def test_xml_format(self):
        # Create a worker with XML formatting enabled
        xml_worker = LLMTaskWorker(
            llm=self.llm,
            prompt="Test prompt",
            output_types=[DummyOutputTask],
            use_xml=True,
        )

        # Create a test task
        test_task = DummyTask(content="Test content")

        # Get the formatted task
        formatted_task = xml_worker._format_task(test_task)

        # Verify it contains XML tags
        self.assertIn("<DummyTask>", formatted_task)
        self.assertIn("<content>Test content</content>", formatted_task)
        self.assertIn("</DummyTask>", formatted_task)

        # Verify JSON is used when use_xml is False (default worker)
        json_format = self.worker._format_task(test_task)
        self.assertIn('"content":', json_format)
        self.assertIn('"Test content"', json_format)


class CustomLLMTaskWorker(LLMTaskWorker):
    def pre_process(self, task: Task) -> Optional[Task]:
        return None


class TestLLMTaskWorkerPromptTemplate(unittest.TestCase):
    def setUp(self):
        self.llm = LLMInterface()
        self.mock_client = Mock()
        self.llm.client = self.mock_client
        self.worker = CustomLLMTaskWorker(
            llm=self.llm, prompt="Test instruction", output_types=[DummyOutputTask]
        )

    def test_prompt_template_omission(self):
        # Create input task
        input_task = DummyTask(content="Test content")

        # Mock LLM's generate_full_prompt method
        self.llm.generate_full_prompt = Mock(return_value="test prompt")

        # Get the full prompt
        _ = self.worker.get_full_prompt(input_task)

        # Verify that generate_full_prompt was called with the correct template
        self.llm.generate_full_prompt.assert_called_once()
        template_arg = self.llm.generate_full_prompt.call_args[1]["prompt_template"]

        # Check that PROMPT_TEMPLATE is not used (no {task} parameter)
        self.assertNotIn("{task}", template_arg)
        self.assertIn("{instructions}", template_arg)
        self.assertIn("{format_instructions}", template_arg)

    def test_get_full_prompt_variations(self):
        # Scenario 1: pre_process returns a task, support_structured_outputs=True
        worker_processed_structured = LLMTaskWorker(
            llm=self.llm, prompt="Test instruction", output_types=[DummyOutputTask]
        )
        worker_processed_structured.llm.support_structured_outputs = True
        worker_processed_structured.llm.generate_full_prompt = Mock(
            return_value="test prompt"
        )
        input_task = DummyTask(content="Test content")

        _ = worker_processed_structured.get_full_prompt(input_task)
        worker_processed_structured.llm.generate_full_prompt.assert_called_once()
        template_arg = worker_processed_structured.llm.generate_full_prompt.call_args[
            1
        ]["prompt_template"]
        self.assertIn("{task}", template_arg)
        self.assertIn("{instructions}", template_arg)
        self.assertNotIn("{format_instructions}", template_arg)

        # Scenario 2: pre_process returns a task, support_structured_outputs=False
        worker_processed_no_structure = LLMTaskWorker(
            llm=self.llm, prompt="Test instruction", output_types=[DummyOutputTask]
        )
        worker_processed_no_structure.llm.support_structured_outputs = False
        worker_processed_no_structure.llm.generate_full_prompt = Mock(
            return_value="test prompt"
        )

        _ = worker_processed_no_structure.get_full_prompt(input_task)
        worker_processed_no_structure.llm.generate_full_prompt.assert_called_once()
        template_arg = worker_processed_no_structure.llm.generate_full_prompt.call_args[
            1
        ]["prompt_template"]
        self.assertIn("{task}", template_arg)
        self.assertIn("{instructions}", template_arg)
        self.assertIn("{format_instructions}", template_arg)

        # Scenario 3: pre_process returns None, support_structured_outputs=True
        worker_no_processed_structured = CustomLLMTaskWorker(
            llm=self.llm, prompt="Test instruction", output_types=[DummyOutputTask]
        )
        worker_no_processed_structured.llm.support_structured_outputs = True
        worker_no_processed_structured.llm.generate_full_prompt = Mock(
            return_value="test prompt"
        )

        _ = worker_no_processed_structured.get_full_prompt(input_task)
        worker_no_processed_structured.llm.generate_full_prompt.assert_called_once()
        template_arg = (
            worker_no_processed_structured.llm.generate_full_prompt.call_args[1][
                "prompt_template"
            ]
        )
        self.assertNotIn("{task}", template_arg)
        self.assertIn("{instructions}", template_arg)
        self.assertNotIn("{format_instructions}", template_arg)

        # Scenario 4: pre_process returns None, support_structured_outputs=False
        worker_no_processed_no_structure = CustomLLMTaskWorker(
            llm=self.llm, prompt="Test instruction", output_types=[DummyOutputTask]
        )
        worker_no_processed_no_structure.llm.support_structured_outputs = False
        worker_no_processed_no_structure.llm.generate_full_prompt = Mock(
            return_value="test prompt"
        )

        _ = worker_no_processed_no_structure.get_full_prompt(input_task)
        worker_no_processed_no_structure.llm.generate_full_prompt.assert_called_once()
        template_arg = (
            worker_no_processed_no_structure.llm.generate_full_prompt.call_args[1][
                "prompt_template"
            ]
        )
        self.assertNotIn("{task}", template_arg)
        self.assertIn("{instructions}", template_arg)
        self.assertIn("{format_instructions}", template_arg)


class InputTask(Task):
    data: str


class OutputTask(Task):
    result: str


class DeclarativeInputWorker(LLMTaskWorker):
    llm_input_type: Type[Task] = InputTask
    output_types: List[Type[Task]] = [OutputTask]


class ExplicitInputWorker(LLMTaskWorker):
    output_types: List[Type[Task]] = [OutputTask]

    def consume_work(self, task: InputTask):
        return super().consume_work(task)


class TestLLMTaskWorkerInputType(unittest.TestCase):
    def setUp(self):
        self.llm = LLMInterface()
        self.mock_client = Mock()
        self.llm.client = self.mock_client

        self.declarative_worker = DeclarativeInputWorker(
            llm=self.llm, prompt="Test prompt"
        )
        self.explicit_worker = ExplicitInputWorker(llm=self.llm, prompt="Test prompt")

    def test_input_type_specification(self):
        # Both workers should accept InputTask
        self.assertEqual(self.declarative_worker.get_task_class(), InputTask)
        self.assertEqual(self.explicit_worker.get_task_class(), InputTask)

        # Test that both workers can process InputTask
        input_task = InputTask(data="test data")
        output_task = OutputTask(result="test result")
        self.llm.generate_pydantic = Mock(return_value=output_task)

        # Test declarative worker
        with patch("planai.llm_task.LLMTaskWorker.publish_work") as mock_publish:
            self.declarative_worker._invoke_llm(input_task)
            mock_publish.assert_called_once_with(
                task=output_task, input_task=input_task
            )

        # Test explicit worker
        with patch("planai.llm_task.LLMTaskWorker.publish_work") as mock_publish:
            self.explicit_worker._invoke_llm(input_task)
            mock_publish.assert_called_once_with(
                task=output_task, input_task=input_task
            )


class DummyMediaTask(MediaTask):
    content: str


class TestLLMTaskWorkerWithMediaTask(unittest.TestCase):
    def setUp(self):
        self.llm = LLMInterface()
        self.mock_client = Mock()
        self.llm.client = self.mock_client
        self.worker = LLMTaskWorker(
            llm=self.llm, prompt="Test prompt", output_types=[DummyOutputTask]
        )

    def test_images_passed_to_llm(self):
        # Create a MediaTask with images
        image_urls = ["image1.jpg", "image2.jpg"]
        media_task = DummyMediaTask(content="Test with images", images=image_urls)

        # Mock the LLM's generate_pydantic method
        output_task = DummyOutputTask(result="Test output")
        self.llm.generate_pydantic = Mock(return_value=output_task)

        # Call _invoke_llm with the media task
        with patch("planai.llm_task.LLMTaskWorker.publish_work"):
            self.worker._invoke_llm(media_task)

        # Verify that generate_pydantic was called with the correct images parameter
        self.llm.generate_pydantic.assert_called_once()
        called_kwargs = self.llm.generate_pydantic.call_args[1]
        self.assertEqual(called_kwargs["images"], image_urls)

    def test_images_not_passed_for_regular_task(self):
        # Create a regular Task (not a MediaTask)
        regular_task = DummyTask(content="Test without images")

        # Mock the LLM's generate_pydantic method
        output_task = DummyOutputTask(result="Test output")
        self.llm.generate_pydantic = Mock(return_value=output_task)

        # Call _invoke_llm with the regular task
        with patch("planai.llm_task.LLMTaskWorker.publish_work"):
            self.worker._invoke_llm(regular_task)

        # Verify that generate_pydantic was called with images=None
        self.llm.generate_pydantic.assert_called_once()
        called_kwargs = self.llm.generate_pydantic.call_args[1]
        self.assertIsNone(called_kwargs["images"])


if __name__ == "__main__":
    unittest.main()
