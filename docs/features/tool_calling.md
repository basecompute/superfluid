# Tool calling

Superfluid supports OpenAI-style tool calling on every runtime. Tools are rendered into the prompt by the model's own chat template, and calls are parsed out of the output by a parser learned from that same template, so each model is told the format it was trained on.

## Example

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8453/v1", api_key="unused")
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}]
reply = client.chat.completions.create(
    model="basecompute/Qwen3.8-27B",
    messages=[{"role": "user", "content": "What is the weather in Oslo?"}],
    tools=tools,
    tool_choice="auto",
)
print(reply.choices[0].message.tool_calls)
```

To continue, append the assistant message with its `tool_calls` and a `tool` message carrying `tool_call_id` and the result as `content`.

The same tools work on the [Anthropic API](../serving/anthropic_api.md) (`tools` with `input_schema`, `tool_use` / `tool_result` blocks) and the [Ollama API](../serving/ollama_api.md).

## `tool_choice`

| value | tools declared | decoding |
|---|---|---|
| `"auto"` (default) | yes | a structural tag holds any call to its schema; free text otherwise |
| `"none"` | no | unconstrained; the model is never told the tools exist |
| `"required"` | yes | must be a call to some declared tool |
| `{"type":"function","function":{"name":"f"}}` | yes | must be a call to `f`; an undeclared name is a 400 |

- Unknown or malformed values fall back to `auto`.
- Declared tools win over `response_format`: unless `tool_choice` is `none`, including the default `auto`, `response_format` is not applied.
- A forced choice whose grammar cannot be compiled is a 400, never served unconstrained.
- On the Anthropic route there is no `tool_choice` and decoding is not constrained.

## Supported call formats

The format is learned at load by rendering one synthetic call through the model's template.

| wire | example | families |
|---|---|---|
| `json` | `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` | Qwen3, many ChatML models |
| delimited XML | `<function=f><parameter=k>v</parameter></function>` | Qwen3.5, Qwen3.6, Qwen3.8, Nemotron 3 Nano |
| `glm` | `f<arg_key>k</arg_key><arg_value>v</arg_value>` | GLM-5.x |
| `harmony` | a Harmony message addressed `to=functions.f` | gpt-oss |
| `gemma` | `call:fn{k:v}` | Gemma 4 |
| `atem` | a message addressed `to=f` holding `<atem:invoke name="f"><atem:parameter name="k">v</atem:parameter></atem:invoke>` | Muse Glimmer |

`--tool-call-parser auto|json|atem|gemma|harmony|glm` overrides the learned format; it is accepted only when it agrees with the model's template.

For wires that write values raw (XML, GLM, ATEM), each argument is typed from the tool's JSON Schema: a `string` property stays a string even when it reads `8080`.

Muse Glimmer addresses a call to the tool by name, so a tool cannot be named `self`, `user` or `commentary`, which are whom its other messages are for: a request that declares one is a 400. So is a chat request that declares a `namespace` tool: declare each function by its dotted name (`mail.send`), as the Responses API does for a namespace. An argument's value ends at its first `</atem:parameter>`, so a string cannot hold that tag.

## Streaming

A streamed call opens with an entry carrying `index`, `id` and `function.name` once the name is known, then `function.arguments` fragments on the same index at token cadence, then `finish_reason: "tool_calls"`. JSON wires stream raw argument bytes. Delimited wires (the `<function=…>` / `<parameter=…>` calls of Qwen3.5 and later, Qwen4 included) stream an argument the tool's schema declares a `string` as the model writes it, so a file's `content` arrives piece by piece; any other argument, and every argument of a request that sent no schema for it, arrives once it closes. Gemma 4 streams a quoted string argument as it is written and any other once it closes. Harmony, GLM and ATEM calls arrive whole once they close. Fragments concatenate to the non-streaming `arguments`.

## Malformed calls

- The JSON parser repairs common faults (a markdown fence, surrounding prose, trailing commas, an unterminated tail) but never invents a call.
- A call that still does not parse is returned as text in `content`, so output is never silently dropped.
- A reply cut by `max_tokens` finishes with `length`; any call in it may be incomplete and should not be run.

## Reasoning with tools

Return the assistant's reasoning with its tool call as `reasoning_content` (or `reasoning`) on the assistant message. Templates that need prior reasoning in the prompt (gpt-oss, Qwen3.6 with `preserve_thinking`) receive it. See [Chat templates](chat_templates.md).
