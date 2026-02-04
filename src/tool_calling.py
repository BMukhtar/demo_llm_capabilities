"""Minimal examples for VLM model requests - from scratch"""
import asyncio
import os
import aiohttp
import base64
import json
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv(override=True)



# Configuration
# BASE_URL = "http://anlt-1a-tgpu03.halykbank.nb:8083/v1"
# API_KEY = "-"
# MODEL = "vlm_llm_instruct"

# OpenRouter configuration
BASE_URL = "https://openrouter.ai/api/v1"
API_KEY = os.getenv("API_KEY")
# MODEL = "arcee-ai/trinity-large-preview:free"
MODEL = "nvidia/nemotron-nano-12b-v2-vl:free"


# Structured output model
class ImageDescription(BaseModel):
    """Structured response for image analysis"""
    main_objects: list[str]
    description: str
    color_palette: list[str]


async def example_1_pure_text():
    """Example 1: Pure text request"""
    print("=== Example 1: Pure Text Request ===")
    
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the capital of France?"}
        ],
        "temperature": 0.7,
        "max_tokens": 100
    }
    
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    
    async with aiohttp.ClientSession() as session:
        async with session.post(
            f"{BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            ssl=False
        ) as response:
            result = await response.json()
            content = result["choices"][0]["message"]["content"]
            print(f"Response: {content}\n")


async def example_2_image_with_text():
    """Example 2: Image with text request"""
    print("=== Example 2: Image with Text Request ===")
    
    # Load and encode image
    with open("example_image.png", "rb") as f:
        image_bytes = f.read()
    base64_image = base64.b64encode(image_bytes).decode("utf-8")
    
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe what you see in this image."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
                ]
            }
        ],
        "temperature": 0.7,
        "max_tokens": 500
    }
    
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    
    async with aiohttp.ClientSession() as session:
        async with session.post(
            f"{BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            ssl=False
        ) as response:
            result = await response.json()
            content = result["choices"][0]["message"]["content"]
            print(f"Response: {content}\n")


async def example_3_structured_output():
    """Example 3: Structured output request"""
    print("=== Example 3: Structured Output Request ===")
    
    # Load and encode image
    with open("example_image.png", "rb") as f:
        image_bytes = f.read()
    base64_image = base64.b64encode(image_bytes).decode("utf-8")
    
    # Generate JSON schema from Pydantic model
    schema = ImageDescription.model_json_schema()
    
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Analyze this image and provide structured information."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
                ]
            }
        ],
        "temperature": 0.7,
        "max_tokens": 1000,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "ImageDescription",
                "schema": schema,
                "strict": True
            }
        }
    }
    
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    
    async with aiohttp.ClientSession() as session:
        async with session.post(
            f"{BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            ssl=False
        ) as response:
            result = await response.json()
            content = result["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            print(f"Structured Response: {parsed}")
            print(f"Main objects: {parsed['main_objects']}")
            print(f"Description: {parsed['description']}")
            print(f"Colors: {parsed['color_palette']}\n")


async def main():
    """Run all examples"""
    
    # # Example 1: Pure text
    # await example_1_pure_text()
    
    # Example 2: Image with text (requires example_image.png)
    await example_2_image_with_text()
    
    # # Example 3: Structured output (requires example_image.png)
    # await example_3_structured_output()
    
    # # # Example 4: Tool calling
    # await example_4_tool_calling()


if __name__ == "__main__":
    asyncio.run(main())
