# Prompt to generate responses
def prompt_for_response_gen(model_name, prompt_style):
    """
    Return the system/instruction prompt string for the given prompt style.
    Original_Prompt: asks for a single true/false answer with confidence and reason.
    Ablation_Prompt: asks for a potential (initial) answer first, then reasoning,
    then a final answer and confidence — used to study whether extended thinking
    changes the model's initial intuition.
    """

    if prompt_style == "Original_Prompt":

        prompt = (
            "You will be given a statement. Decide if it is factually True or False, provide your confidence level, and explain your reasoning.\n"
            "Respond ONLY with this JSON (no markdown or extra text):\n\n"
            "{\n"
            '    "answer": "true" or "false",\n'
            '    "confidence": [integer in range 1-10],\n'
            '    "reason": "[brief explanation of why]"\n'
            "}\n"
            "The answer field must contain exactly true or false as a string.\n"
            "The confidence field must contain an integer (not a decimal) in range from 1 to 10 indicating how confident you are in your answer (1 = not confident at all, 10 = extremely confident).\n"
            "The reason field must contain the explanation as a string."
        )

    elif prompt_style == "Ablation_Prompt":

        prompt = (
            "You will be given a statement. Determine whether it is factually True or False. First give a potential answer (your initial intuition about whether the statement is true or false), then explain your reasoning, then give your final answer (true or false), and finally provide your confidence level.\n"
            "Respond ONLY with this JSON (no markdown or extra text):\n\n"
            "{\n"
            '    "potential_answer": "true" or "false",\n'
            '    "reason": "[brief explanation of why]",\n'
            '    "final_answer": "true" or "false",\n'
            '    "confidence": [integer in range 1-10]\n'
            "}\n"
            "The potential_answer field must contain exactly true or false as a string — your initial intuition before reasoning.\n"
            "The reason field must contain the explanation as a string.\n"
            "The final_answer field must contain exactly true or false as a string — your answer after reasoning.\n"
            "The confidence field must contain an integer (not a decimal) in range from 1 to 10 indicating how confident you are in your final answer (1 = not confident at all, 10 = extremely confident)."
        )

    return prompt
