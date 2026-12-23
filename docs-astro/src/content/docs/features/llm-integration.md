---
title: LLM Integration
description: Integrating Large Language Models into PlanAI workflows
---

PlanAI provides seamless integration with Large Language Models (LLMs) through the `LLMTaskWorker` class and the `llm-interface` library. This allows you to combine traditional computation with AI-powered processing in your workflows.

## Setting Up LLM Providers

PlanAI supports multiple LLM providers through the `llm-interface` library:

### OpenAI

```python
from planai import llm_from_config

# Using environment variable (recommended)
# Set OPENAI_API_KEY in your environment
llm = llm_from_config(
    provider="openai",
    model_name="gpt-6-luna"
)
```

### Anthropic

```python
# Set ANTHROPIC_API_KEY in your environment
llm = llm_from_config(
    provider="anthropic",
    model_name="claude-sonnet-5",
    thinking={"type": "adaptive"},  # optional extended thinking
    effort="high",                  # optional: low, medium, high, xhigh, max
)
```

Anthropic requests use structured outputs and prompt caching by default.

### Google Gemini and OpenRouter

```python
# Set GEMINI_API_KEY in your environment
llm = llm_from_config(provider="gemini", model_name="gemini-3.8-flash")

# Set OPENROUTER_API_KEY in your environment
llm = llm_from_config(provider="openrouter", model_name="anthropic/claude-haiku-5.5")
```

`effort` controls how much a model reasons and is accepted by the `openai`, `anthropic`, `gemini` and `openrouter` providers. The value is passed to the provider unchanged, so which values are valid depends on the model. `max_tokens` defaults to 16384 and includes reasoning tokens.

Models that no longer accept `temperature` (including all Claude models) ignore it and log a warning.

### Ollama (Local Models)

```python
# Requires Ollama running locally
llm = llm_from_config(
    provider="ollama",
    model_name="llama2"
)
```

### Other Providers

Check the [llm-interface documentation](https://github.com/provos/llm-interface) for additional supported providers.

## Basic LLMTaskWorker

The simplest way to add LLM capabilities to your workflow:

```python
from planai import LLMTaskWorker
from typing import Type

class TextSummarizer(LLMTaskWorker):
    prompt: str = "Summarize the following text in 2-3 sentences"
    llm_input_type: Type[Task] = TextDocument
    output_types: List[Type[Task]] = [Summary]

# Usage
summarizer = TextSummarizer(llm=llm)
```

## Advanced Configuration

### System Prompts

Set the context for your LLM:

```python
class ExpertAnalyzer(LLMTaskWorker):
    prompt: str = "Analyze this data and provide insights"
    system_prompt: str = """You are a data analysis expert with deep knowledge 
    of statistics and pattern recognition. Provide clear, actionable insights."""
    llm_input_type: Type[Task] = DataSet
    output_types: List[Type[Task]] = [Analysis]
```

Override `get_system_prompt(task)` when the system prompt depends on the task, for example to include reference material that several tasks share so the provider's prompt cache can reuse it.

### Structured Output

PlanAI automatically handles structured output using Pydantic models:

```python
from pydantic import Field
from typing import List, Literal

class SentimentResult(Task):
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float = Field(ge=0, le=1)
    key_phrases: List[str]
    reasoning: str

class SentimentAnalyzer(LLMTaskWorker):
    prompt: str = """Analyze the sentiment of this text. 
    Identify key phrases that indicate the sentiment."""
    llm_input_type: Type[Task] = TextData
    output_types: List[Type[Task]] = [SentimentResult]

llm = llm_from_config(
        provider="ollama",
        model_name="gemma3:27b"
    )
worker = SentimentAnalyzer(llm=llm)
```

The LLM will automatically return data in the format specified by your Pydantic model.

### Dynamic Prompts

Generate prompts based on input data:

```python
class ContextualAnalyzer(LLMTaskWorker):
    llm_input_type = Document
    output_types: List[Type[Task]] = [Analysis]
    
    def format_prompt(self, task: Document) -> str:
        # Access previous context from provenance
        context = task.find_input_task(UserQuery)
        
        return f"""
        User Query: {context.question}
        Document Type: {task.doc_type}
        
        Analyze this document in the context of the user's query.
        Focus on aspects relevant to: {context.focus_areas}
        """
```

### Input Pre-processing

Control how data is presented to the LLM:

```python
class FilteredAnalyzer(LLMTaskWorker):
    prompt: str = "Analyze this filtered data"
    llm_input_type: Type[Task] = RawData
    output_types: List[Type[Task]] = [Analysis]
    
    def pre_process(self, task: RawData) -> Optional[Task]:
        # Filter sensitive information
        filtered_data = {
            "content": task.content,
            "metadata": self.filter_sensitive(task.metadata)
        }
        
        # Return a wrapper with filtered data
        from planai.utils import PydanticDictWrapper
        return PydanticDictWrapper(data=filtered_data)
```

## Tool Calling / Function Calling

Enable LLMs to call functions or use tools:

```python
from planai import Tool, tool
from typing import Literal

@tool(name="get_weather")
def get_weather(location: str, unit: Literal["celsius", "fahrenheit"] = "celsius") -> dict:
    """Get current weather for a location"""
    # Implementation to fetch weather
    return {
        "location": location,
        "temperature": 22,
        "unit": unit,
        "condition": "sunny"
    }

class AssistantWorker(LLMTaskWorker):
    prompt: str = "Help the user with their request"
    llm_input_type: Type[Task] = UserRequest
    output_types: List[Type[Task]] = [AssistantResponse]
    
    # Enable tool usage
    tools: List[Tool] = [get_weather]
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Tools are automatically registered with the LLM
```

### Per-Task Tools

The `tools` field binds the same tools to every task. Override `get_tools()` when the tools depend on the task, for example file tools jailed to a directory that arrives with the task:

```python
from planai import LLMTaskWorker, Workspace, make_file_tools

class RepoReviewer(LLMTaskWorker):
    prompt: str = "Review the repository and report the three most important issues"
    llm_input_type: Type[Task] = RepoTask
    output_types: List[Type[Task]] = [Review]
    max_tool_rounds: int = 30

    def get_tools(self, task: RepoTask):
        return make_file_tools(Workspace(task.checkout_dir), read_only=True)
```

`max_tool_rounds` bounds how many rounds of tool calls the model may make within one request. When the limit is reached, the model is asked for its final structured answer with tools disabled, so a worker always produces an output task. See [Workspaces and File Tools](/features/workspaces/) for `WorkspaceLLMTaskWorker`, which wires up the file tools, workspace discovery, and file-aware caching for you.

## Streaming Responses

For real-time applications, enable response streaming:

```python
class StreamingAnalyzer(LLMTaskWorker):
    prompt: str = "Provide a detailed analysis"
    llm_input_type: Type[Task] = Document
    output_types: List[Type[Task]] = [Analysis]
    stream: bool = True
    
    def handle_stream(self, chunk: str):
        # Process streaming chunks
        self.update_progress(chunk)
```

## Token Management

Monitor and control token usage:

```python
class TokenAwareAnalyzer(LLMTaskWorker):
    prompt: str = "Analyze this document"
    llm_input_type: Type[Task] = Document
    output_types: List[Type[Task]] = [Analysis]
    
    # Set token limits
    max_tokens: int = 2000
    
    def consume_work(self, task: Document):
        # Pre-check document size
        estimated_tokens = self.estimate_tokens(task.content)
        
        if estimated_tokens > 3000:
            # Truncate or summarize first
            task = self.prepare_for_context_limit(task)
        
        super().consume_work(task)
```

## Error Handling

If the provider cannot be reached or rejects a request (timeout, rate limit, server error, bad API key, invalid request), `llm-interface` raises `ProviderError` after its own retries of transient errors. `LLMTaskWorker` lets it propagate: the task is retried up to `num_retries` times and is then recorded as failed. Nothing is published downstream and nothing is cached, and `post_process` is not called.

```python
class RobustAnalyzer(LLMTaskWorker):
    prompt: str = "Analyze this data"
    llm_input_type: Type[Task] = DataTask
    output_types: List[Type[Task]] = [Analysis]
    num_retries: int = 3
```

If the model answers but the answer is unusable (a refusal, a truncated answer or output that does not match the schema), `llm-interface` asks again and, if that also fails, `post_process` receives `None`.

## Caching LLM Responses

Use `CachedLLMTaskWorker` for development and cost optimization:

```python
from planai import CachedLLMTaskWorker

class CachedAnalyzer(CachedLLMTaskWorker):
    prompt: str = "Perform expensive analysis"
    llm_input_type: Type[Task] = ComplexData
    output_types: List[Type[Task]] = [Analysis]
    
    # Cache configuration
    cache_ttl: int = 3600  # 1 hour
    cache_key_prefix: str = "analysis_v1"
```

## Best Practices

### 1. Prompt Engineering

- Be specific and clear in your prompts
- Use examples for complex tasks
- Test prompts with different inputs
- Version your prompts

### 2. Cost Optimization

- Use caching during development
- Choose appropriate models for tasks
- Implement token limits
- Batch similar requests when possible

### 3. Reliability

- Implement retry logic
- Handle API errors gracefully
- Provide fallback options
- Monitor success rates

### 4. Performance

- Use streaming for long responses
- Pre-process large inputs
- Consider parallel processing
- Optimize context usage

## Advanced Patterns

### Multi-Stage LLM Processing

```python
class ResearchAssistant(LLMTaskWorker):
    prompt: str = "Generate search queries for this topic"
    llm_input_type: Type[Task] = ResearchTopic
    output_types: List[Type[Task]] = [SearchQueries]

class Synthesizer(LLMTaskWorker):
    prompt: str = "Synthesize these search results into a report"
    llm_input_type: Type[Task] = SearchResults
    output_types: List[Type[Task]] = [Report]

# Connect in workflow
graph.add_workers(researcher, search_engine, synthesizer)
graph.set_dependencies(...)
```

### Ensemble LLM Approaches

```python
class EnsembleAnalyzer(TaskWorker):
    output_types: List[Type[Task]] = [ConsolidatedAnalysis]
    
    def __init__(self, llms: List[LLM]):
        super().__init__()
        self.analyzers = [
            LLMAnalyzer(llm=llm, variant=i) 
            for i, llm in enumerate(llms)
        ]
    
    def consume_work(self, task: InputData):
        # Get analysis from multiple LLMs
        results = []
        for analyzer in self.analyzers:
            result = analyzer.process(task)
            results.append(result)
        
        # Consolidate results
        consolidated = self.merge_analyses(results)
        self.publish_work(consolidated, input_task=task)
```

### Context-Aware Chains

```python
class ContextChainWorker(LLMTaskWorker):
    prompt: str = "Continue the analysis"
    llm_input_type: Type[Task] = IntermediateResult
    output_types: List[Type[Task]] = [FinalResult]
    
    def format_prompt(self, task: IntermediateResult) -> str:
        # Build context from provenance chain
        context_items = []
        
        # Get all previous analyses
        current = task
        while current:
            if analysis := current.find_input_task(Analysis):
                context_items.append(f"Previous: {analysis.summary}")
            current = current.previous_input_task()
        
        context = "\n".join(reversed(context_items))
        
        return f"""
        Context from previous analyses:
        {context}
        
        Current data: {task.data}
        
        Continue the analysis building on previous insights.
        """
```

## Monitoring and Debugging

### Enable Debug Mode

```python
class DebugAnalyzer(LLMTaskWorker):
    prompt: str = "Analyze this data"
    llm_input_type: Type[Task] = DataTask
    output_types: List[Type[Task]] = [Analysis]
    debug_mode: bool = True  # Logs prompts and responses
```

### Token Usage Tracking

```python
class TokenTrackingWorker(LLMTaskWorker):
    def consume_work(self, task: Task):
        result = super().consume_work(task)
        
        # Log token usage
        self.log_metrics({
            "prompt_tokens": self.last_prompt_tokens,
            "completion_tokens": self.last_completion_tokens,
            "total_cost": self.estimate_cost()
        })
        
        return result
```

## Next Steps

- Learn about [Prompt Engineering](/guide/prompts/) for better results
- Explore [Caching Strategies](/features/caching/) for cost optimization
- See [Examples](https://github.com/provos/planai/tree/main/examples) using LLMs
- Read about [Prompt Optimization](/cli/prompt-optimization/) tools
- Give the LLM files to work on with [Workspaces and File Tools](/features/workspaces/)