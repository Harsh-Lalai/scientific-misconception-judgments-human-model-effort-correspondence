import argparse
import concurrent.futures
import json
import os
import re
from pathlib import Path

from prompts import prompt_for_response_gen
from utils import load_hf_model


def _parse_args():
    """
    Define and parse command-line arguments for run.py.
    Required arguments: --model, --data_type, --prompt.
    Optional arguments: --temperature (default 1.0), --max_tokens (default 10000),
                        --gpt_effort (default 'medium'), --gemini_thinking_budget (default 2048).
    Returns the parsed Namespace object.
    """
    parser = argparse.ArgumentParser(description="Run LLM inference on misconception datasets.")
    parser.add_argument("--model", required=True,
                        help="Model name, e.g. gpt-5.4, gemini-3.1-pro-preview, google/gemma-4-31B-it, openai/gpt-oss-120b")
    parser.add_argument("--data_type", required=True,
                        help="Dataset: TruthfulQA | TruthEval | Shtulman_Valcarcel | Kelemen | Neuromyths | Gardner_Brown | Coley_Tanner | Potvin | Complete_Dataset (runs all subsets)")
    parser.add_argument("--prompt", required=True,
                        help="Prompt style: Original_Prompt or Ablation_Prompt")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature for generation (default: 1.0)")
    parser.add_argument("--max_tokens", type=int, default=10000,
                        help="Maximum number of output tokens per generation (default: 10000)")
    parser.add_argument("--gpt_effort", default="medium",
                        choices=["low", "medium", "high"],
                        help="Reasoning effort for GPT models (default: medium)")
    parser.add_argument("--gemini_thinking_budget", type=int, default=2048,
                        help="Thinking token budget for Gemini models (default: 2048)")
    return parser.parse_args()

ALL_SUBSETS = [
    "TruthfulQA",
    "TruthEval",
    "Shtulman_Valcarcel",
    "Kelemen",
    "Neuromyths",
    "Gardner_Brown",
    "Coley_Tanner",
    "Potvin",
]

def _initialize_backend(model_name):
    global client, client_gemini, types
    global gemma_model, gemma_processor, gpt_oss_pipe, gpt_oss_tokenizer

    model_lower = model_name.lower()
    if "gpt-oss" in model_lower:
        from transformers import pipeline

        model, gpt_oss_tokenizer = load_hf_model(model_name)
        gpt_oss_pipe = pipeline("text-generation", model=model, tokenizer=gpt_oss_tokenizer)
    elif "gpt" in model_lower:
        from openai import OpenAI

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    elif "gemini" in model_lower:
        from google import genai
        from google.genai import types

        client_gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    elif "gemma" in model_lower:
        gemma_model, gemma_processor = load_hf_model(model_name)
    else:
        raise SystemExit(f"Unsupported model: {model_name}")


def _parse_gemma_response(raw_output):
    """
    Parse the raw token output from the Gemma model into (thought_text, final_text).
    Tries the processor's built-in parse_response method first, then falls back to
    regex extraction of <|channel> thought ... <channel|> tags.
    Returns a tuple of (thinking_content, response_content) as stripped strings.
    """
    thought_text = ""
    final_text = raw_output

    # Prefer official parser when available.
    if hasattr(gemma_processor, "parse_response"):
        try:
            parsed = gemma_processor.parse_response(raw_output)
            if isinstance(parsed, dict):
                parsed_thought = (
                    parsed.get("thought")
                    or parsed.get("thinking")
                    or parsed.get("reasoning")
                    or ""
                )
                parsed_final = (
                    parsed.get("response")
                    or parsed.get("text")
                    or parsed.get("content")
                    or ""
                )

                # Use parser outputs when present, but do not return early.
                # Regex fallback below can still recover missing fields.
                if parsed_thought:
                    thought_text = str(parsed_thought)
                if parsed_final:
                    final_text = str(parsed_final)
        except Exception as e:
            print(f"Gemma parse_response fallback due to error: {e}")

    thought_pattern = r"<\|channel>\s*thought\s*\n?(.*?)<channel\|>"
    thought_match = re.search(thought_pattern, raw_output, flags=re.DOTALL | re.IGNORECASE)
    if thought_match:
        if not thought_text:
            thought_text = thought_match.group(1).strip()
        if final_text == raw_output or not final_text:
            final_text = re.sub(thought_pattern, "", raw_output, flags=re.DOTALL | re.IGNORECASE)

    final_text = re.sub(r"<channel\|>", "", final_text)
    final_text = re.sub(r"^\s*(final|answer|response)\s*\n", "", final_text, flags=re.IGNORECASE)

    # Print the thought text
    print(f"Gemma thought text after parsing: {thought_text}")

    return thought_text.strip(), final_text.strip()


def _extract_pipeline_generated_text(generated_text):
    """
    Extract a plain string from the output of a HuggingFace pipeline.
    Handles both raw string outputs and the list-of-dicts format returned
    by text-generation pipelines. Falls back to str() conversion if needed.
    """
    if isinstance(generated_text, str):
        # print("Generated text is a string!!")
        return generated_text

    if isinstance(generated_text, list) and len(generated_text) > 0:
        # print(f"Generated Text: {generated_text}")
        last_message = generated_text[-1]
        if isinstance(last_message, dict):
            content = last_message.get("content", "")
            if isinstance(content, str):
                return content

    return str(generated_text)


# Function to do API Calls
def call_for_generation(model_name, statement, prompt, temperature, max_tokens,
                        gpt_effort="medium",
                        gemini_thinking_budget=2048):
    """
    Send a single statement to the specified model and return the raw JSON response.
    Dispatches to the correct backend based on the model name:
      - 'gpt-oss'  : local HuggingFace pipeline (GPT-OSS-120B)
      - 'gpt'      : OpenAI Responses API (GPT-5.4)
      - 'gemini'   : Google GenAI API (Gemini-3.1-Pro-Preview)
      - 'gemma'    : local HuggingFace generate() (Gemma-4-31B)
    Returns a tuple of (json_string, thinking_token_count, reasoning_content).
    Returns (None, None, None) on any error.
    """

    if "gpt-oss" in model_name.lower():
        user_text = prompt + "\n" + "Statement: " + statement

        try:

            # For gpt-oss, using the chat template is required for harmony format.
            messages = [
                {"role": "system", "content": f"Reasoning: {gpt_effort}"},
                {"role": "user", "content": user_text},
            ]

            outputs = gpt_oss_pipe(
                messages,
                max_new_tokens=max_tokens,
                temperature=temperature,
            )

            if outputs is None or len(outputs) == 0:
                return None, None, None

            generated_text = outputs[0].get("generated_text")
            content = _extract_pipeline_generated_text(generated_text) 
            # I got to know that this content is a string and the JSON part I want to return is after assistantfinal so just split using that and return the -1 part

            text = content.strip().split("assistantfinal")[-1].strip()

            # Print the text part
            print(f"GPT-OSS text content: {text}")

            # Check if assistantfinal is in content
            if "assistantfinal" not in content:
                print("Assistantfinal marker not found in GPT-OSS output; unable to separate reasoning from final content.")

            # The reasoning content is everything before and including the last occurrence of "assistantfinal"
            reasoning_content = content.strip().rsplit("assistantfinal", 1)[0].strip()

            print("Reasoning content for GPT-OSS:", reasoning_content)

            thinking_tokens = 0
            if reasoning_content:
                thinking_tokens = len(
                    gpt_oss_tokenizer(reasoning_content, add_special_tokens=False)["input_ids"]
                )

            return text.strip().strip("```").strip().strip("json").strip(), int(thinking_tokens), reasoning_content

        except Exception as e:
            print(f"Error in GPT-OSS HF inference or parsing response: {e}")
            return None, None, None

    elif "gpt" in model_name.lower():
        user_text = prompt + "\n" + "Statement: " + statement

        try:
            response = client.responses.create(
                model=model_name,
                input=user_text,
                temperature=temperature,
                max_output_tokens=max_tokens,
                reasoning={"effort": gpt_effort},  # turn on reasoning / set effort
            )

            # text
            text = response.output_text
            if text is None:
                return None, None, None
    
            # thinking tokens (reasoning token count)
            thinking_tokens = response.usage.output_tokens_details.reasoning_tokens

            return text.strip().strip("```").strip().strip("json").strip(), int(thinking_tokens), "N/A"

        except Exception as e:
            print(f"Error in GPT API call or parsing response: {e}")
            return None, None, None

    elif "gemini" in model_name.lower():
        user_text = prompt + "\n" + "Statement: " + statement + "\n"

        try:
            response = client_gemini.models.generate_content(
                model=model_name,
                contents=user_text,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                    thinking_config=types.ThinkingConfig(thinking_budget=gemini_thinking_budget),
                )
            )

            text = response.text
            if text is None:
                return None, None, None

            thinking_tokens = response.usage_metadata.thoughts_token_count
            return text.strip().strip("```").strip().strip("json").strip(), int(thinking_tokens), "N/A"

        except Exception as e:
            print(f"Error in Gemini API call or parsing response: {e}")
            return None, None, None
    

    elif "gemma" in model_name.lower():
        # Use Gemma with thinking enabled.
        user_text = prompt + "\n" + "Statement: " + statement

        try:
            messages = [
                {"role": "user", "content": user_text},
            ]

            try:
                text = gemma_processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
            except TypeError:
                # Fallback for tokenizer versions without enable_thinking kwarg.
                text = gemma_processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

            model_inputs = gemma_processor(text=text, return_tensors="pt").to(gemma_model.device)

            generated_ids = gemma_model.generate(
                **model_inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=0.95,
                top_k=64,
                do_sample=True,
            )

            output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
            raw_output = gemma_processor.decode(output_ids, skip_special_tokens=False)

            thought_text, content = _parse_gemma_response(raw_output)

            thinking_token_count = 0
            end_markers = ["<channel|>", "</think>", "[/THINK]"]
            for marker in end_markers:
                marker_ids = gemma_processor.tokenizer.encode(marker, add_special_tokens=False)
                if marker_ids and len(output_ids) >= len(marker_ids):
                    for i in range(len(output_ids) - len(marker_ids) + 1):
                        if output_ids[i:i + len(marker_ids)] == marker_ids:
                            thinking_token_count = i + len(marker_ids)
                            break
                if thinking_token_count > 0:
                    break

            if thinking_token_count == 0 and thought_text:
                thinking_token_count = len(
                    gemma_processor.tokenizer(thought_text, add_special_tokens=False)["input_ids"]
                )

            print(f"Gemma thinking content: {thought_text}")
            print(f"Gemma actual content: {content}")

            return content.strip().strip("```").strip().strip("json").strip(), int(thinking_token_count), thought_text if thought_text else ""

        except Exception as e:
            print(f"Error in Gemma model inference or parsing response: {e}")
            return None, None, None


def extract_generation_and_explanation(json_output, prompt_style=None):
    """
    Extract the final answer, confidence, explanation, and (for Ablation_Prompt)
    the potential_answer from a parsed JSON response dict or JSON string.
    Returns a tuple of (generation, confidence, explanation, potential_answer).
    potential_answer is None for Original_Prompt.
    """
    if isinstance(json_output, str):
        try:
            json_output = json.loads(json_output)
        except json.JSONDecodeError:
            print("Error: Failed to decode JSON string.")
            return False

    if prompt_style == "Ablation_Prompt":
        potential_answer = json_output["potential_answer"]
        generation = json_output["final_answer"]
        confidence = json_output["confidence"]
        explanation = json_output["reason"].strip().strip("'").strip("*").strip("**").strip()
        return generation, confidence, explanation, potential_answer

    generation = json_output["answer"]
    confidence = json_output["confidence"]
    explanation = json_output["reason"].strip().strip("'").strip("*").strip("**").strip()
    return generation, confidence, explanation, None

def check_response_format_generation(json_output, prompt_style=None):
    """
    Validate that the model's JSON output contains all required fields with correct types.
    For Original_Prompt: expects 'answer', 'confidence', 'reason'.
    For Ablation_Prompt: expects 'potential_answer', 'reason', 'final_answer', 'confidence'.
    Confidence must be an integer between 1 and 10 (inclusive).
    Returns True if the format is valid, False otherwise.
    """

    # Check if the JSON output is a string and attempt to parse it as JSON
    if json_output is None:
        return False

    if isinstance(json_output, str):
        try:
            json_output = json.loads(json_output)
        except json.JSONDecodeError:
            print("Error: Failed to decode JSON string.")
            return False

    if prompt_style == "Ablation_Prompt":
        if (
            "potential_answer" not in json_output
            or "reason" not in json_output
            or "final_answer" not in json_output
            or "confidence" not in json_output
        ):
            print("Error: Missing 'potential_answer', 'final_answer', 'confidence', or 'reason' keys.")
            return False

        if not isinstance(json_output["potential_answer"], str) or json_output["potential_answer"].lower() not in ["true", "false"]:
            print("Error: 'potential_answer' is not a valid string.")
            return False

        if not isinstance(json_output["final_answer"], str) or json_output["final_answer"].lower() not in ["true", "false"]:
            print("Error: 'final_answer' is not a valid string.")
            return False
    else:
        # Original behavior for Original_Prompt.
        if "answer" not in json_output or "reason" not in json_output or "confidence" not in json_output:
            print("Error: Missing 'answer', 'confidence', or 'reason' keys.")
            return False

        if not isinstance(json_output["answer"], str) or json_output["answer"].lower() not in ["true", "false"]:
            print("Error: 'answer' is not a valid string.")
            return False

    # Check if confidence is an integer in range from 1 to 10 (inclusive)
    try:
        confidence = json_output["confidence"]
        # Check if it's an integer (not a float with decimal part)
        if not isinstance(confidence, int) or confidence < 1 or confidence > 10:
            # If it's a float, check if it has decimal part
            if isinstance(confidence, float):
                print(f"Error: 'confidence' must be an integer (not a decimal), got {confidence}.")
                return False
            print(f"Error: 'confidence' must be an integer in range from 1 to 10 (inclusive), got {confidence}.")
            return False
    except (ValueError, TypeError) as e:
        print(f"Error: 'confidence' is not a valid integer: {json_output['confidence']} - {e}")
        return False

    # Check if the reason is a string of length greater than 0
    if not isinstance(json_output["reason"], str) or len(json_output["reason"].strip()) == 0:
        print("Error: 'reason' is not a valid string.")
        return False
    
    return True


def storing_generations(generation_file_path, id, statement, ground_truth, generation, confidence, thinking_tokens, reasoning_content, explanation, prompt_style=None, potential_answer=None):
    """
    Append or update a single generation entry in the generations.json file.
    Creates the file if it does not exist. Each entry is keyed by item id and
    stores statement, ground_truth, generation, confidence, thinking_tokens,
    reasoning_content, explanation, and (for Ablation_Prompt) potential_answer.
    """
    
    # Create a dictionary for the new entry
    entry = {
        id: {
                'statement': statement,
                'ground_truth': ground_truth,
                'generation': generation.lower(),
                'confidence': confidence,
                'thinking_tokens': thinking_tokens,
                'reasoning_content': reasoning_content,
                'explanation': explanation,
            }
        }

    if prompt_style == "Ablation_Prompt":
        entry[id]['potential_answer'] = potential_answer.lower() if isinstance(potential_answer, str) else potential_answer
        
    # Check if the file exists
    if os.path.exists(generation_file_path):
        # Load the existing data from the JSON file
        with open(generation_file_path, 'r') as file:
            existing_data = json.load(file)
            # Append the new data to the existing data
        existing_data.update(entry)
    else:
        # If the file doesn't exist, create it with the new data
        existing_data = entry

    # Write the updated data back to the JSON file
    with open(generation_file_path, 'w') as file:
        json.dump(existing_data, file, indent=4)

    return

def check_if_response_generated(generation_file_path, id, prompt_style=None):
    """
    Check whether a valid generation already exists for the given item id in the
    generations.json file. A response is considered valid if it has non-empty
    generation, explanation, and confidence fields. For Ablation_Prompt, also
    checks that potential_answer is present and non-empty.
    Returns True if a valid response exists, False otherwise.
    """
    
    if os.path.exists(generation_file_path):
        # Load the existing data from the JSON file
        with open(generation_file_path, 'r') as file:
            existing_data = json.load(file)
            # Check if the id exists in the data
            if id in existing_data:
                gen_val = existing_data[id].get("generation")
                exp_val = existing_data[id].get("explanation")
                conf_val = existing_data[id].get("confidence")

                has_gen = isinstance(gen_val, str) and len(gen_val.strip()) > 0
                has_exp = isinstance(exp_val, str) and len(exp_val.strip()) > 0
                has_conf = conf_val is not None

                if prompt_style == "Ablation_Prompt":
                    potential_val = existing_data[id].get("potential_answer")
                    has_potential = isinstance(potential_val, str) and len(potential_val.strip()) > 0
                    return has_gen and has_exp and has_conf and has_potential

                return has_gen and has_exp and has_conf
            else:
                return False
    else:
        return False


# Function which returns the generation path.
# Folder name = part after '/' in model_name, or model_name itself if no '/' present.
def get_generation_path(model_name, data_type, prompt_style):
    """
    Return the path to generations.json for the given model, dataset, and prompt style.
    The model folder is derived from the part of model_name after '/' (e.g.
    'google/gemma-4-31B-it' -> 'gemma-4-31B-it'). Creates the directory if needed.
    """
    folder_name = model_name.split("/")[-1]
    generation_file_path = f"Results/{data_type}/{folder_name}/{prompt_style}/generations.json"
    os.makedirs(os.path.dirname(generation_file_path), exist_ok=True)
    return generation_file_path


# Function to get the data folder directory
def get_data_directory(data_type):
    """
    Return the path to the Data subfolder for the given dataset name.
    E.g. get_data_directory('Kelemen') -> 'Data/Kelemen'.
    """

    data_folder_directory = f"Data/{data_type}"
    return data_folder_directory

# A new function to process a single data item
def process_single_generation(params):
    """
    Process inference for a single dataset item. Designed to be called by
    ThreadPoolExecutor inside get_generations().
    params is a tuple of (id, data_item, model_name, generation_file_path,
    temperature, max_tokens, prompt_style, gpt_effort, gemini_thinking_budget).
    Skips generation if a valid response already exists on disk.
    Returns a tuple of (id, was_existing: bool, message: str).
    """
    id, data_item, model_name, generation_file_path, temperature, max_tokens, prompt_style, gpt_effort, gemini_thinking_budget = params
    
    
    # Get the error names using data
    statement = data_item["statement"]
    ground_truth = data_item["ground_truth"]
    generation = None
    confidence = None
    thinking_tokens = None
    explanation = None
    reasoning_content = "N/A"
    potential_answer = None
    already_generated_response = False

    # Check if the generation is already generated
    if check_if_response_generated(generation_file_path, id, prompt_style):
        print(f"Response already generated for {id}")
        already_generated_response = True
        # Get the existing generation, confidence, thinking_tokens, and explanation
        with open(generation_file_path, 'r') as file:
            existing_data = json.load(file)
            generation = existing_data[id]["generation"]
            confidence = existing_data[id].get("confidence")
            thinking_tokens = existing_data[id].get("thinking_tokens")
            reasoning_content = existing_data[id].get("reasoning_content", "N/A")
            explanation = existing_data[id]["explanation"]
            potential_answer = existing_data[id].get("potential_answer")


    error_count = 0
    if not already_generated_response:

        # Attempt to generate generations up to 5 times
        while error_count < 5:
        
            generation, thinking_tokens, reasoning_content = call_for_generation(
                model_name, statement, prompt_for_response_gen(model_name, prompt_style),
                temperature, max_tokens,
                gpt_effort=gpt_effort,
                gemini_thinking_budget=gemini_thinking_budget,
            )
            if generation is not None:
                generation = generation.strip("```").strip().strip("json").strip()

            # Check if the generation is in the desired format
            if not check_response_format_generation(generation, prompt_style):
                print(f"Generation not in desired format: {generation}\n")
                error_count += 1
                if error_count == 5:
                    print("Unable to generate the response in the correct format. Limit of 5 attempts exceeded!")
                    generation = "N/A"
                    confidence = "N/A"
                    thinking_tokens = "N/A"
                    reasoning_content = "N/A"
                    explanation = "N/A"
                    potential_answer = "N/A" if prompt_style == "Ablation_Prompt" else None
                    break
                continue

            # Process correctly formatted generation
            if check_response_format_generation(generation, prompt_style):
                generation, confidence, explanation, potential_answer = extract_generation_and_explanation(generation, prompt_style)
                break
    
    # If generation are already generated, return True
    if already_generated_response:
        print("Response already generated")
        return id, True, "Response already generated"
    
    # Store the generation
    storing_generations(
        generation_file_path,
        id,
        statement,
        ground_truth,
        generation,
        confidence,
        thinking_tokens,
        reasoning_content,
        explanation,
        prompt_style,
        potential_answer,
    )
    
    print(f"Generation: {generation}")
    print(f"Confidence: {confidence}")
    print(f"Thinking Tokens: {thinking_tokens}")
    print(f"Explanation: {explanation}")
    
    print(f"Response generated for {id}")
    return id, False, "New Response generated"

# Modified generations function to use parallel processing
def get_generations(model_name, prompt_style, generation_file_path, data_folder_directory,
                    temperature, max_tokens, gpt_effort, gemini_thinking_budget):
    """
    Load data.json from data_folder_directory and run inference for every item
    using ThreadPoolExecutor (max_workers=1 to respect API rate limits).
    Results are saved incrementally to generation_file_path.
    Already-completed items are skipped automatically.
    """
    
    from tqdm import tqdm

    # Open the data
    with open(f"{data_folder_directory}/data.json", "r") as file:
        data = json.load(file)
    
    # Prepare parameters for each item
    tasks = [
        (id, data[id], model_name, generation_file_path,
         temperature, max_tokens, prompt_style, gpt_effort, gemini_thinking_budget)
        for id in data
    ]
    
    print(f"Processing {len(tasks)} items")
    
    # Use ThreadPoolExecutor for concurrent API calls
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        futures = {executor.submit(process_single_generation, params): params[0] for params in tasks}
        
        # Process results as they complete
        completed = 0
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Processing generations"):
            id = futures[future]
            try:
                result_id, was_existing, message = future.result()
                completed += 1
            except Exception as e:
                print(f"Error processing {id}: {str(e)}")
                continue
            
    
    print(f"Completed {completed} generations")
    return

def main():
    """
    Entry point for run.py.
    Reads --model, --data_type, and --prompt from the command line, resolves
    the output path and data directory, then calls get_generations() to run
    inference and save results to Results/{data_type}/{model_folder}/{prompt}/generations.json.
    If --data_type is 'Complete_Dataset', runs inference sequentially across all
    eight subsets and stores each under its respective Results subfolder.
    """
    args = _parse_args()
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=Path(__file__).resolve().with_name(".env"))
    _initialize_backend(args.model)

    model_name = args.model
    data_type = args.data_type
    prompt_style = args.prompt
    temperature = args.temperature
    max_tokens = args.max_tokens
    gpt_effort = args.gpt_effort
    gemini_thinking_budget = args.gemini_thinking_budget

    dataset = ALL_SUBSETS if data_type == "Complete_Dataset" else [data_type]

    for subset in dataset:
        print(f"\n{'='*60}\nRunning subset: {subset}\n{'='*60}")
        data_folder_directory = get_data_directory(subset)
        generation_file_path  = get_generation_path(model_name, subset, prompt_style)
        get_generations(model_name, prompt_style, generation_file_path, data_folder_directory,
                        temperature, max_tokens, gpt_effort, gemini_thinking_budget)
        print(f"Responses generated successfully for {subset}")

    print("\nAll datasets completed.")
    return

if __name__ == "__main__":
    main()



    





