"""
VLM API Demo Examples
=====================
Demonstrates Vision-Language Model capabilities:
1. Pure text completion
2. Image-to-Markdown extraction
3. Structured output (JSON schema)
4. Chain-of-Thought reasoning with structured output
"""
import asyncio
import os
import json
import base64
from pathlib import Path
from typing import Type, TypeVar

import aiohttp
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv(override=True)

T = TypeVar("T", bound=BaseModel)


# =============================================================================
# Configuration
# =============================================================================

# Local deployment
# BASE_URL = "http://anlt-1a-tgpu03.halykbank.nb:8083/v1"
# API_KEY = "-"
# MODEL = "vlm_llm_instruct"

# OpenRouter configuration
BASE_URL = "https://openrouter.ai/api/v1"
API_KEY = os.getenv("API_KEY")
MODEL = "nvidia/nemotron-nano-12b-v2-vl:free"

# HTTP headers for aiohttp requests
HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

# Paths
SCRIPT_DIR = Path(__file__).parent
IMAGE_PATH = SCRIPT_DIR / "example_image.png"
OUTPUT_DIR = SCRIPT_DIR / "outputs"

# Output files
OUTPUT_DEMO1 = OUTPUT_DIR / "demo1_text_completion.txt"
OUTPUT_DEMO2 = OUTPUT_DIR / "demo2_receipt_markdown.md"
OUTPUT_DEMO3 = OUTPUT_DIR / "demo3_structured_data.json"
OUTPUT_DEMO4 = OUTPUT_DIR / "demo4_cot_analysis.json"


# =============================================================================
# Pydantic Models for Structured Output
# =============================================================================

class ReceiptItem(BaseModel):
    """Single item on receipt"""
    quantity: int
    name: str
    price: float


class ReceiptData(BaseModel):
    """Structured receipt data extraction"""
    store_name: str
    items: list[ReceiptItem]
    total: float
    cash_given: float
    change: float


class ReceiptAnalysisWithReasoning(BaseModel):
    """Chain-of-Thought analysis with step-by-step reasoning"""
    step_by_step_analysis: str
    calculated_total: float
    receipt_total: float
    totals_match: bool
    discrepancy: float


# =============================================================================
# Helper Functions
# =============================================================================

def ensure_output_dir():
    """Create output directory if it doesn't exist"""
    OUTPUT_DIR.mkdir(exist_ok=True)


def save_output(path: Path, content: str):
    """Save content to file and print confirmation"""
    ensure_output_dir()
    with open(path, "w") as f:
        f.write(content)
    print(f"Saved to: {path}")


def load_image_base64(path: Path) -> str:
    """Load image and return base64 encoded string"""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def pydantic_to_json_schema(model: Type[BaseModel]) -> dict:
    """Convert a Pydantic model to an OpenAI-compatible JSON schema response_format"""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": model.__name__,
            "strict": True,
            "schema": model.model_json_schema(),
        },
    }


async def call_api(payload: dict) -> dict:
    """Make API call using aiohttp and return raw JSON response"""
    url = f"{BASE_URL}/chat/completions"
    async with aiohttp.ClientSession() as session:
        async with session.post(url, headers=HEADERS, json=payload) as resp:
            resp.raise_for_status()
            data = await resp.json()
    print(f"DEBUG - Response: {json.dumps(data, indent=2, ensure_ascii=False)}")
    return data


def get_content(response: dict) -> str:
    """Extract assistant message content from raw API response"""
    return response["choices"][0]["message"]["content"]


def get_reasoning(response: dict) -> str | None:
    """Extract reasoning/thinking content if present (provider-dependent field)"""
    msg = response["choices"][0]["message"]
    # Different providers use different field names
    return msg.get("reasoning_content") or msg.get("reasoning") or None


def parse_structured(response: dict, model: Type[T]) -> T:
    """Parse the JSON content from API response into a Pydantic model"""
    raw = get_content(response)
    # Strip markdown code fences if present (```json ... ```)
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    return model.model_validate_json(text)


def build_vision_message(text: str, base64_image: str) -> dict:
    """Build a user message with text and image"""
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
        ]
    }


# =============================================================================
# Demo Examples
# =============================================================================

async def demo_1_text_completion():
    """
    Demo 1: Pure Text Completion
    ----------------------------
    Basic text-only request without any images.
    """
    print("\n" + "=" * 60)
    print("DEMO 1: Pure Text Completion")
    print("=" * 60)

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the capital of France?"}
        ],
        "temperature": 0.7,
        "max_tokens": 1500
    }

    result = await call_api(payload)
    content = get_content(result)

    print(f"Response: {content}")
    save_output(OUTPUT_DEMO1, content)


async def demo_2_image_to_markdown():
    """
    Demo 2: Image to Markdown Extraction
    -------------------------------------
    Extract receipt content and format as markdown table.
    Saves output to file.
    """
    print("\n" + "=" * 60)
    print("DEMO 2: Image to Markdown Extraction")
    print("=" * 60)

    base64_image = load_image_base64(IMAGE_PATH)

    prompt = """Extract the receipt content and format it as a markdown document.

Include:
1. Store name as heading
2. Items table with columns: Qty | Item | Price
3. Summary section with Total, Cash, Change

Use proper markdown formatting."""

    payload = {
        "model": MODEL,
        "messages": [build_vision_message(prompt, base64_image)],
    }

    result = await call_api(payload)
    markdown_content = get_content(result)

    print(f"Extracted Markdown:\n{markdown_content}\n")
    save_output(OUTPUT_DEMO2, markdown_content)


async def demo_3_structured_extraction():
    """
    Demo 3: Structured Output (JSON Schema)
    ----------------------------------------
    Extract receipt data into a typed Pydantic model.
    Uses beta.chat.completions.parse() with Pydantic response_format.
    """
    print("\n" + "=" * 60)
    print("DEMO 3: Structured Output (JSON Schema)")
    print("=" * 60)

    base64_image = load_image_base64(IMAGE_PATH)

    prompt = """Extract all receipt information into structured JSON.
Include store name, all items with quantity/name/price, total, cash given, and change."""

    payload = {
        "model": MODEL,
        "messages": [build_vision_message(prompt, base64_image)],
        "response_format": pydantic_to_json_schema(ReceiptData),
    }

    result = await call_api(payload)
    receipt = parse_structured(result, ReceiptData)

    print(f"Store: {receipt.store_name}")
    print(f"Items: {len(receipt.items)}")
    for item in receipt.items:
        print(f"  {item.quantity}x {item.name}: ${item.price:.2f}")
    print(f"Total: ${receipt.total:.2f}")
    print(f"Cash:  ${receipt.cash_given:.2f}")
    print(f"Change: ${receipt.change:.2f}\n")
    save_output(OUTPUT_DEMO3, receipt.model_dump_json(indent=2))


async def demo_4_cot_math_verification():
    """
    Demo 4: Chain-of-Thought + Structured Output
    ---------------------------------------------
    Use step-by-step reasoning to verify receipt math.
    Combines CoT analysis with typed output and system prompt.
    """
    print("\n" + "=" * 60)
    print("DEMO 4: Chain-of-Thought Math Verification")
    print("=" * 60)

    base64_image = load_image_base64(IMAGE_PATH)

    system_prompt = """You are a precise financial auditor assistant.
Your task is to verify receipt calculations with meticulous attention to detail.
Always show your work step-by-step before providing final answers.
Use exact arithmetic - do not round intermediate calculations."""

    user_prompt = """Analyze this receipt image and verify the total is correct.

In your step_by_step_analysis field:
1. List each item with its quantity and unit price
2. Calculate: quantity × price for each item
3. Sum all line totals
4. Compare your calculated total to the receipt total

Then fill in the numeric fields with your findings."""

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            build_vision_message(user_prompt, base64_image)
        ],
        "response_format": pydantic_to_json_schema(ReceiptAnalysisWithReasoning),
    }

    result = await call_api(payload)

    # Show reasoning trace if the model returned one
    reasoning = get_reasoning(result)
    if reasoning:
        print("Reasoning Trace:")
        print("-" * 40)
        print(reasoning)
        print("-" * 40 + "\n")

    analysis = parse_structured(result, ReceiptAnalysisWithReasoning)

    print("Step-by-Step Analysis:")
    print("-" * 40)
    print(analysis.step_by_step_analysis)
    print("-" * 40)
    # show reasoning results
    print(f"Calculated Total: ${analysis.calculated_total:.2f}")
    print(f"Receipt Total:    ${analysis.receipt_total:.2f}")
    print(f"Totals Match:     {analysis.totals_match}")
    print(f"Discrepancy:      ${analysis.discrepancy:.2f}\n")
    save_output(OUTPUT_DEMO4, analysis.model_dump_json(indent=2))


# =============================================================================
# Main
# =============================================================================

async def main():
    """Run all demo examples"""
    print("\nVLM API Demo - Vision-Language Model Capabilities")
    print("=" * 60)

    # await demo_1_text_completion()
    # await demo_2_image_to_markdown()
    # await demo_3_structured_extraction()
    await demo_4_cot_math_verification()

    print("\n" + "=" * 60)
    print("All demos completed!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
