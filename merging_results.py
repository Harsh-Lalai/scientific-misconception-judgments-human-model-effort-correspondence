from imports import *


def main():
    """
    Entry point for merging_results.py.
    Parses --model and --prompt CLI arguments.
    Walks Results/{subset}/{model_folder}/{prompt}/generations.json for every subset folder,
    merges all found entries into a single dict keyed by subset name, and writes the result to
    merged_generations_{model_folder}_{prompt}.json in the current directory.
    The model folder name is derived from the part of --model after '/' if present.
    """
    parser = argparse.ArgumentParser(description="Merge per-subset generation files into one JSON.")
    parser.add_argument("--model", required=True,
                        help="Model name, e.g. gpt-5.4, gemini-3.1-pro-preview, google/gemma-4-31B-it, openai/gpt-oss-120b")
    parser.add_argument("--prompt", required=True,
                        help="Prompt style: Original_Prompt or Ablation_Prompt")
    args = parser.parse_args()

    model_name  = args.model
    prompt_type = args.prompt
    result_type = "generations"

    # If model_name contains '/', use only the part after '/' for folder lookup.
    folder_name = model_name.split("/")[-1]
    file_name   = f"{result_type}.json"

    merged_generations = {}

    for subset_name in sorted(os.listdir("Results")):
        subset_path = os.path.join("Results", subset_name)
        if os.path.isdir(subset_path):
            model_path = os.path.join(subset_path, folder_name)
            if os.path.exists(model_path):
                file_path = os.path.join(model_path, prompt_type, file_name)
                if os.path.exists(file_path):
                    with open(file_path, "r") as f:
                        merged_generations[subset_name] = json.load(f)

    output_path = f"merged_{result_type}_{folder_name}_{prompt_type}.json"
    with open(output_path, "w") as f:
        json.dump(merged_generations, f, indent=2)

    print(f"Saved {output_path}  ({len(merged_generations)} subsets)")


if __name__ == "__main__":
    main()

