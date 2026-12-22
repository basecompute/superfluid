# Structured outputs

Superfluid constrains decoding with a grammar so output matches a JSON schema. It works on every runtime: the baseRT engine compiles grammars itself; llama.cpp, MLX and the mock compile them through llguidance against the model's vocabulary.

## JSON schema

```sh
curl http://127.0.0.1:8453/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "basecompute/Qwen3.8-27B",
  "messages": [{"role": "user", "content": "A planet, as JSON."}],
  "response_format": {"type": "json_schema", "json_schema": {"name": "planet",
    "schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}}
}'
```

With the OpenAI Python client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8453/v1", api_key="unused")
schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
reply = client.chat.completions.create(
    model="basecompute/Qwen3.8-27B",
    messages=[{"role": "user", "content": "A planet, as JSON."}],
    response_format={"type": "json_schema", "json_schema": {"name": "planet", "schema": schema}},
)
print(reply.choices[0].message.content)
```

## `response_format`

| value | effect |
|---|---|
| absent or `{"type": "text"}` | unconstrained |
| `{"type": "json_object"}` | output is a JSON object |
| `{"type": "json_schema", "json_schema": {"schema": {...}}}` | output matches the schema |

A `json_schema` that names no schema is a 400: a missing `json_schema` object, or one with only `name`, `description` and `strict`. A schema given directly as `json_schema`, without the `schema` wrapper, is accepted. On the Responses API, a `json_schema` format needs `schema`. On the Ollama API, `format: "json"` or a schema object does the same. The Anthropic API has no structured-output parameter.

## Rules

- A constraint the client asked for is a contract: a schema that cannot be compiled is a 400 (`response_format grammar did not compile on this engine ...`), never served unconstrained.
- Declared tools win over `response_format`: unless `tool_choice` is `none`, a request with tools is constrained to the tool-call format and `response_format` is not applied. See [Tool calling](tool_calling.md).
- On gpt-oss (Harmony), the schema is applied inside the `final` channel, so the model can still reason first. On Muse Glimmer it is applied to the message addressed to the user, likewise.
- On Qwen4 with reasoning on, the schema is applied after `</think>`, so the model reasons first; with `reasoning_effort: "off"` it binds from the first token.
- A constrained lane is sampled on the host and never speculates.
- The grammar mask is applied before `logit_bias` and penalties. See [Sampling](sampling.md).
