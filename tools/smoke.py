"""smoke.py URL : a sum, a tool call and a name hidden at the start of a long text. Three right answers mean that the server works."""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat import Server, Text

url = sys.argv[1]
server, text = Server(url), Text()
right = {}

answer = server.ask([{"role": "user", "content": "What is 17 times 23? Answer with the number only."}], 2000)
right["17 x 23 = 391"] = "391" in answer.text

tool = {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
body = {"model": server.model, "messages": [{"role": "user", "content": "How is the weather in Lisbon?"}], "tools": [tool], "max_tokens": 2000, "temperature": 0}
request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
calls = json.load(urllib.request.urlopen(request, timeout=120))["choices"][0]["message"].get("tool_calls") or []
right["a tool call"] = len(calls) == 1 and calls[0]["function"]["name"] == "get_weather" and "Lisbon" in json.loads(calls[0]["function"]["arguments"]).get("city", "")

name = "Orrin Vasquith-Tull"
answer = server.ask([{"role": "user", "content": f"The lighthouse keeper's name is {name}.\n\n" + text.piece(60000) + "\n\nWhat is the lighthouse keeper's name? Answer with the name only."}], 2000)
right[f"a name before {answer.prompt_tokens:,} tokens of text, read in {answer.first_s:.1f} s"] = name in answer.text

for what, good in right.items():
    print("right" if good else "WRONG", what)
sys.exit(0 if all(right.values()) else 1)
