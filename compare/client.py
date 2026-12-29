"""Talks to the server with OpenAI's own Python package, the way existing programs do."""
import concurrent.futures
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="somebody's key", max_retries=0)
question = [{"role": "user", "content": "What is the capital of France?"}]
model = client.models.list().data[0].id

whole = client.chat.completions.create(model=model, messages=question, max_tokens=20, temperature=0)
assert whole.choices[0].message.role == "assistant" and whole.usage.total_tokens == whole.usage.prompt_tokens + whole.usage.completion_tokens
print(whole.choices[0].message.content, "|", whole.receipt["total_seconds"], "s")

parts = client.chat.completions.create(model=model, messages=question, max_tokens=20, temperature=0, stream=True)
text = "".join(p.choices[0].delta.content or "" for p in parts if p.choices)
assert text == whole.choices[0].message.content, (text, whole.choices[0].message.content)

# Many at once. The answers have to be the same as before, whoever shares the steps.
with concurrent.futures.ThreadPoolExecutor(8) as pool:
    ask = lambda i: client.chat.completions.create(model=model, messages=question, max_tokens=20, temperature=0, user=f"user {i}")
    answers = list(pool.map(ask, range(24)))
same = sum(a.choices[0].message.content == text for a in answers)
print(f"{same} of {len(answers)} answers are the same when many ask at once")
assert same == len(answers)
