
import os
import time

from pathlib import Path
from functools import lru_cache

from dotenv import load_dotenv

from google import genai

from google.genai import types, errors

from genai.response_schema import (
    AIAnalysisResponse,
    validate_analysis
)


# 1. CONFIGURATION


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

LLM_PROVIDER = "Google Gemini"

LLM_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
)

TEMPERATURE = float(
    os.getenv("LLM_TEMPERATURE", "0.2")
)

MAX_OUTPUT_TOKENS = int(
    os.getenv("LLM_MAX_OUTPUT_TOKENS", "8192")
)

MAX_RETRIES = int(
    os.getenv("LLM_MAX_RETRIES", "3")
)

RETRYABLE_STATUS_CODES = {
    408, 429, 500, 502, 503, 504
}



# 2. INITIALIZE GEMINI CLIENT


@lru_cache(maxsize=1)
def initialize_llm():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:

        raise ValueError(
            "GEMINI_API_KEY is missing from .env"
        )

    client = genai.Client(

        api_key=api_key,

        http_options=types.HttpOptions(
            timeout=120000
        )
    )

    print("Gemini client initialized.")

    print(f"LLM model: {LLM_MODEL}")

    return client



# 3. GENERATE STRUCTURED ANALYSIS

def generate_analysis(
    system_prompt,
    user_prompt
):

    if not system_prompt.strip():

        raise ValueError(
            "System prompt cannot be empty."
        )

    if not user_prompt.strip():

        raise ValueError(
            "User prompt cannot be empty."
        )

    if MAX_RETRIES < 1:

        raise ValueError(
            "LLM_MAX_RETRIES must be at least 1."
        )

    client = initialize_llm()

    start_time = time.perf_counter()

    for attempt in range(
        1,
        MAX_RETRIES + 1
    ):

        try:

            print(
                f"Generating AI analysis "
                f"(attempt {attempt}/{MAX_RETRIES})..."
            )

            response = client.models.generate_content(
    model=LLM_MODEL,
    contents=user_prompt,
    config=types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=TEMPERATURE,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        response_mime_type="application/json"
    )
)

        except errors.APIError as error:

            status_code = getattr(
                error,
                "code",
                None
            )

            if (

                status_code not in
                RETRYABLE_STATUS_CODES

                or attempt == MAX_RETRIES
            ):

                raise RuntimeError(
                    f"Gemini API request failed "
                    f"with status {status_code}."
                ) from None

            wait_time = min(
                2 ** attempt,
                30
            )

            print(
                f"Temporary API error: {status_code}"
            )

            print(
                f"Retrying in {wait_time} seconds..."
            )

            time.sleep(wait_time)

            continue

        # Do not accept incomplete or blocked responses.

        candidates = response.candidates or []

        if not candidates:

            raise RuntimeError(
                "Gemini returned no response candidates."
            )

        finish_reason = getattr(
            candidates[0].finish_reason,
            "value",
            candidates[0].finish_reason
        )

        if finish_reason != "STOP":

            raise RuntimeError(
                f"Response incomplete or blocked: "
                f"{finish_reason}"
            )

        response_text = response.text

        if not response_text:

            raise RuntimeError(
                "Gemini returned an empty response."
            )

        # Validate JSON structure.

        analysis = validate_analysis(
            response_text
        )

        usage = response.usage_metadata

        token_usage = {

            "input_tokens": getattr(
                usage,
                "prompt_token_count",
                None
            ),

            "output_tokens": getattr(
                usage,
                "candidates_token_count",
                None
            ),

            "total_tokens": getattr(
                usage,
                "total_token_count",
                None
            )
        }

        execution_time = round(

            time.perf_counter() - start_time,

            2
        )

        return {

            "provider": LLM_PROVIDER,

            "model": LLM_MODEL,

            "temperature": TEMPERATURE,

            "analysis": analysis,

            "token_usage": token_usage,

            "execution_time_seconds":
                execution_time,

            "attempts": attempt
        }

    raise RuntimeError(
        "LLM generation failed."
    )
