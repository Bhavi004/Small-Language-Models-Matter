from jinja2 import Environment, FileSystemLoader
from pathlib import Path
import json
import re

def get_system_prompt(template_dir : Path, template_path: str, prompt_args: dict):
    env = Environment(loader=FileSystemLoader(str(template_dir)))
    template = env.get_template(template_path)
    return template.render(prompt_args)



def parse_model_output(model_output: str):
    # Find first valid JSON object
    match = re.search(r"\{[\s\S]*\}", model_output)
    if not match:
        raise ValueError("No JSON object found in model output")

    json_str = match.group(0)

    # Fix common LLM errors
    json_str = re.sub(r"^\{\s*\{", "{", json_str)

    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        print("==== EXTRACTED JSON ====")
        print(json_str)
        raise
