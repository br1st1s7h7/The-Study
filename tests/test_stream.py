from llm import stream_response

for token in stream_response(
    "Explain machine learning in 100 words.",
    max_tokens=200
):
    print(token, end="", flush=True)

print()