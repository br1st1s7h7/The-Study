
import time
import json
import requests

from requests.adapters import HTTPAdapter


# ==================================================
# CONFIGURATION
# ==================================================

OLLAMA_URL = "http://localhost:11434"

MODEL = "qwen2.5:3b"
EMBEDDING_MODEL = "nomic-embed-text"

CONTEXT_WINDOW = 8192
KEEP_ALIVE = "15m"
REQUEST_TIMEOUT = 600


# ==================================================
# PERSISTENT HTTP SESSION
# ==================================================

session = requests.Session()

adapter = HTTPAdapter(
    pool_connections=4,
    pool_maxsize=4
)

session.mount("http://", adapter)


# ==================================================
# PERFORMANCE UTILITIES
# ==================================================

def seconds(nanoseconds):

    return nanoseconds / 1e9


def tokens_per_second(tokens, duration):

    duration_seconds = seconds(duration)

    if duration_seconds <= 0:
        return 0.0

    return tokens / duration_seconds


# ==================================================
# GENERATION PERFORMANCE REPORT
# ==================================================

def print_generation_report(
    result,
    prompt,
    model,
    max_tokens,
    start_time,
    first_token_time=None
):

    total_duration = result.get(
        "total_duration", 0
    )

    load_duration = result.get(
        "load_duration", 0
    )

    prompt_eval_count = result.get(
        "prompt_eval_count", 0
    )

    prompt_eval_duration = result.get(
        "prompt_eval_duration", 0
    )

    eval_count = result.get(
        "eval_count", 0
    )

    eval_duration = result.get(
        "eval_duration", 0
    )

    prompt_speed = tokens_per_second(
        prompt_eval_count,
        prompt_eval_duration
    )

    generation_speed = tokens_per_second(
        eval_count,
        eval_duration
    )

    elapsed = time.perf_counter() - start_time

    done_reason = result.get(
        "done_reason", "unknown"
    )

    print("\n" + "=" * 55)
    print("OLLAMA GENERATION REPORT")
    print("=" * 55)

    print(f"Model              : {model}")
    print(f"Context window     : {CONTEXT_WINDOW}")
    print(f"Prompt characters  : {len(prompt):,}")
    print(f"Input tokens       : {prompt_eval_count:,}")
    print(f"Output tokens      : {eval_count:,}")
    print(f"Output token limit : {max_tokens}")

    print("-" * 55)

    print(
        f"Model loading      : "
        f"{seconds(load_duration):.2f} sec"
    )

    print(
        f"Prompt processing  : "
        f"{seconds(prompt_eval_duration):.2f} sec"
    )

    if first_token_time is not None:

        print(
            f"Time to first token: "
            f"{first_token_time:.2f} sec"
        )

    print(
        f"Output generation  : "
        f"{seconds(eval_duration):.2f} sec"
    )

    print(
        f"Total Ollama time  : "
        f"{seconds(total_duration):.2f} sec"
    )

    print(
        f"Total request time : "
        f"{elapsed:.2f} sec"
    )

    print("-" * 55)

    print(
        f"Prompt speed       : "
        f"{prompt_speed:.2f} tokens/sec"
    )

    print(
        f"Generation speed   : "
        f"{generation_speed:.2f} tokens/sec"
    )

    print(f"Completion reason  : {done_reason}")

    reported_tokens = (
        prompt_eval_count + eval_count
    )

    if reported_tokens >= CONTEXT_WINDOW * 0.90:

        print(
            "[WARNING] Reported token usage "
            "is approaching the context limit."
        )

    if done_reason == "length":

        print(
            "[WARNING] Generation reached "
            "its output or context limit."
        )

    print("=" * 55)


# ==================================================
# REQUEST VALIDATION
# ==================================================

def validate_request(prompt, max_tokens):

    if not prompt or not prompt.strip():

        raise ValueError(
            "Prompt cannot be empty."
        )

    if not 0 < max_tokens < CONTEXT_WINDOW:

        raise ValueError(
            "Invalid output token limit."
        )


# ==================================================
# CREATE OLLAMA PAYLOAD
# ==================================================

def create_payload(
    prompt,
    model,
    max_tokens,
    stream=False
):

    return {
        "model": model,
        "prompt": prompt,
        "stream": stream,
        "keep_alive": KEEP_ALIVE,
        "options": {
            "temperature": 0.1,
            "num_ctx": CONTEXT_WINDOW,
            "num_predict": max_tokens
        }
    }


# ==================================================
# STREAMING LLM RESPONSE
# ==================================================

def stream_response(
    prompt,
    model=MODEL,
    max_tokens=500,
    on_complete=None
):

    validate_request(prompt, max_tokens)

    start_time = time.perf_counter()

    first_token_time = None
    final_result = None
    received_text = False

    payload = create_payload(
        prompt,
        model,
        max_tokens,
        stream=True
    )

    try:

        with session.post(
            f"{OLLAMA_URL}/api/generate",
            json=payload,
            stream=True,
            timeout=(10, REQUEST_TIMEOUT)
        ) as response:

            response.raise_for_status()

            response.encoding = "utf-8"

            for line in response.iter_lines(
                chunk_size=1,
                decode_unicode=True
            ):

                if not line:
                    continue

                try:

                    result = json.loads(line)

                except json.JSONDecodeError as e:

                    raise RuntimeError(
                        "Invalid streaming response "
                        "received from Ollama."
                    ) from e

                if result.get("error"):

                    raise RuntimeError(
                        result["error"]
                    )

                token = result.get(
                    "response", ""
                )

                if token:

                    if first_token_time is None:

                        first_token_time = (
                            time.perf_counter()
                            - start_time
                        )

                    if token.strip():
                        received_text = True

                    yield token

                if result.get("done", False):

                    final_result = result

                    break

    except requests.exceptions.ConnectionError as e:

        raise RuntimeError(
            "Cannot connect to Ollama. "
            "Make sure ollama serve is running."
        ) from e

    except requests.exceptions.Timeout as e:

        raise RuntimeError(
            "Ollama streaming timed out."
        ) from e

    except requests.exceptions.RequestException as e:

        raise RuntimeError(
            f"Ollama streaming failed: {e}"
        ) from e

    if final_result is None:

        raise RuntimeError(
            "Ollama stream ended unexpectedly."
        )

    if not received_text:

        raise RuntimeError(
            "The language model returned "
            "an empty response."
        )

    print_generation_report(
        result=final_result,
        prompt=prompt,
        model=model,
        max_tokens=max_tokens,
        start_time=start_time,
        first_token_time=first_token_time
    )
    if on_complete is not None:
        on_complete(final_result)


# ==================================================
# NON-STREAMING LLM RESPONSE
# ==================================================

def generate_response(
    prompt,
    model=MODEL,
    max_tokens=500,
    on_token=None,
    return_metadata=False
):

    # Optional streaming callback
    # Existing callers remain compatible.

    if on_token is not None:

        generated_parts = []
        metadata = {}

        for token in stream_response(
            prompt,
            model=model,
            max_tokens=max_tokens,
            on_complete=metadata.update
        ):

            generated_parts.append(token)

            on_token(token)

        text = "".join(generated_parts)
        return (text, metadata) if return_metadata else text

    # Standard non-streaming generation

    validate_request(prompt, max_tokens)

    start_time = time.perf_counter()

    payload = create_payload(
        prompt,
        model,
        max_tokens,
        stream=False
    )

    try:

        response = session.post(
            f"{OLLAMA_URL}/api/generate",
            json=payload,
            timeout=(10, REQUEST_TIMEOUT)
        )

        response.raise_for_status()

        result = response.json()

    except requests.exceptions.ConnectionError as e:

        raise RuntimeError(
            "Cannot connect to Ollama. "
            "Make sure ollama serve is running."
        ) from e

    except requests.exceptions.Timeout as e:

        raise RuntimeError(
            "Ollama generation timed out."
        ) from e

    except requests.exceptions.RequestException as e:

        raise RuntimeError(
            f"Ollama request failed: {e}"
        ) from e

    if result.get("error"):

        raise RuntimeError(result["error"])

    generated_text = result.get(
        "response", ""
    )

    if not generated_text.strip():

        raise RuntimeError(
            "The language model returned "
            "an empty response."
        )

    print_generation_report(
        result=result,
        prompt=prompt,
        model=model,
        max_tokens=max_tokens,
        start_time=start_time
    )

    return (generated_text, result) if return_metadata else generated_text


# ==================================================
# EMBEDDING GENERATION
# ==================================================

def generate_embeddings(texts):

    if not texts:
        return []

    start_time = time.perf_counter()

    try:

        response = session.post(
            f"{OLLAMA_URL}/api/embed",
            json={
                "model": EMBEDDING_MODEL,
                "input": texts,
                "keep_alive": KEEP_ALIVE
            },
            timeout=(10, REQUEST_TIMEOUT)
        )

        response.raise_for_status()

        result = response.json()

    except requests.exceptions.ConnectionError as e:

        raise RuntimeError(
            "Cannot connect to Ollama "
            "for embedding generation."
        ) from e

    except requests.exceptions.Timeout as e:

        raise RuntimeError(
            "Embedding generation timed out."
        ) from e

    except requests.exceptions.RequestException as e:

        raise RuntimeError(
            f"Embedding request failed: {e}"
        ) from e

    if result.get("error"):

        raise RuntimeError(result["error"])

    embeddings = result.get(
        "embeddings", []
    )

    if len(embeddings) != len(texts):

        raise RuntimeError(
            "Unexpected number of embeddings returned."
        )

    elapsed = time.perf_counter() - start_time

    print(
        f"[EMBEDDINGS] "
        f"{len(texts)} passages | "
        f"{elapsed:.2f} seconds"
    )

    return embeddings
