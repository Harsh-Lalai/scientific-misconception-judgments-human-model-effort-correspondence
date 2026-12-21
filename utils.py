import os
import re

def load_hf_model(model_name):
    """
    Load a HuggingFace model and its processor/tokenizer from the Hub.
    Supported models:
      - google/gemma-4-31B or google/gemma-4-31B-it : returns (model, processor)
      - openai/gpt-oss-120b                          : returns (model, tokenizer)
    Uses the HUGGINGFACE_TOKEN environment variable for authentication.
    Models are loaded in auto dtype with automatic device mapping.
    """

    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    huggingface_token = os.getenv("HUGGINGFACE_TOKEN")

    if model_name == "google/gemma-4-31B" or model_name == "google/gemma-4-31B-it":

        processor = AutoProcessor.from_pretrained(
            model_name,
            token=huggingface_token
        )

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto",
            token=huggingface_token
        )

        return model, processor

    elif model_name == "openai/gpt-oss-120b":

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            token=huggingface_token
        )

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto",
            token=huggingface_token
        )

        return model, tokenizer

    raise ValueError(f"Unsupported local model: {model_name}")


# Extract json form of the hugging face model output
def extract_json_after_assistant(raw_output):
    """
    Extracts and validates JSON from the assistant section of the raw model output.
    """
    # Define the marker for the assistant's response
    assistant_marker = "assistant"

    # Check if the assistant marker exists in the raw output
    if assistant_marker in raw_output:
        # Extract everything after the assistant marker
        assistant_content = raw_output.split(assistant_marker, 1)[1].strip()

        # Use regex to extract the first JSON block
        json_match = re.search(r'\{.*?\}', assistant_content, re.DOTALL)
        if json_match:
            json_string = json_match.group(0)  # Extract the JSON string
            return json_string
        else:
            print(f"No Json output: {raw_output}")
