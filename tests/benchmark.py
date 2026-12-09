
import time

from llm import generate_response


sample = """
Machine learning is a branch of artificial intelligence
that enables computers to learn patterns from data.
Supervised learning uses labelled datasets, while
unsupervised learning identifies hidden patterns.
Model evaluation measures how well a trained model
generalizes to unseen observations.
"""



for size in [24000, 30000, 36000]:

    text = (
        sample * (size // len(sample) + 1)
    )[:size]

    prompt = f"""
Summarize the following text concisely.
Keep the response under 80 words.

{text}
"""

    print("\n")
    print("#" * 55)
    print(f"BENCHMARK: {size:,} CHARACTERS")
    print("#" * 55)

    start = time.perf_counter()

    result = generate_response(
        prompt,
        model="qwen2.5:3b",
        max_tokens=120
    )

    elapsed = time.perf_counter() - start

    print(f"Elapsed time: {elapsed:.2f} seconds")
    print(f"Summary: {result}")
