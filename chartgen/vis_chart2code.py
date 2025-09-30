"""
Description: 
    Load a split of the seed dataset from HuggingFace, iterate through its chart images, and, using a vision-language model, generate Python code that redraws each chart.

Usage:
    python chart2code.py <output_dir>

Arguments:
    output_dir: Directory to save the seed images and generated code.

Output:
    - {root}/train_input_images/image_00000.png 
    - {root}/train_generated_codes/generated_response00000.md

Vision-language moddel specification: 
    Model ID: microsoft/Phi-3.5-vision-instruct
    Docs: https://huggingface.co/microsoft/Phi-3.5-vision-instruct

Seed Dataset: 
    Dataset ID: HuggingFaceM4/ChartQA
    Docs: https://huggingface.co/datasets/HuggingFaceM4/ChartQA
"""

import os
import sys
import random
import time
from tqdm import tqdm

from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor
import glob

# Initialize the model (using HF AutoClass)
model_id = "microsoft/Phi-3.5-vision-instruct"
model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    device_map="cuda", 
    trust_remote_code=True, 
    torch_dtype="auto",
    attn_implementation="eager"  # Explicitly use eager attention implementation
)
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, num_crops=16)

# Define the prompt
messages = [ # make sure to add image placeholder to the prompt
    {"role": "user", "content": "<|image_1|>\nPlease take a look at this chart image. Consider you are a data visualization expert, and generate python code that perfectly reconstructs this chart image. Make sure to redraw both the data points and the overall semantics and style of the chart as best as possible. In addition, ensure that the python code is executable, and enclosed within triple backticks and labeled with python, like this: ```python \n <your code here> \n ```."},
]

# Load chart images from local folder
local_images_dir = os.path.join(os.path.dirname(__file__), '..', 'vis_images')
local_images_dir = os.path.normpath(local_images_dir)
image_paths = sorted(glob.glob(os.path.join(local_images_dir, '*')))
if len(image_paths) == 0:
    raise RuntimeError(f"No images found in {local_images_dir}")

# Create output directory if it doesn't exist
root = sys.argv[1]
vis_code_root = os.path.join(root, 'vis_generated_codes')
os.makedirs(vis_code_root, exist_ok=True)

def main():
    # set random seed
    seed = int(time.time() * 1000)
    random.seed(seed)

    # Use every file in the local images directory
    ids = list(range(len(image_paths)))
    random.shuffle(ids)

    for idx in tqdm(ids, desc="Processing chart images"):
        img_file = image_paths[idx]
        # Load image with PIL
        pil_img = Image.open(img_file).convert('RGB')

        # Process the input
        prompt = processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(prompt, [pil_img], return_tensors="pt").to("cuda:0")
        
        # Query the model
        generation_args = {
        "max_new_tokens": 2000,
        "temperature": 0.0,
        "do_sample": False,
        }
        generate_ids = model.generate(**inputs, eos_token_id=processor.tokenizer.eos_token_id, **generation_args)

        # Extract model output
        generate_ids = generate_ids[:, inputs['input_ids'].shape[1]:]
        response = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

        # Save the generated output to a separate .md file for each iteration.
        # Use the source image filename as prefix for the md file.
        src_basename = os.path.basename(img_file)
        name_prefix = os.path.splitext(src_basename)[0]
        # sanitize filename for filesystem safety
        safe_prefix = ''.join(c if c.isalnum() or c in ('-', '_') else '_' for c in name_prefix)
        output_file_path = os.path.join(vis_code_root, f'{safe_prefix}_code.md')
        with open(output_file_path, 'w') as f:
            f.write(f'## Image {safe_prefix}\n')
            # Link to the original vis_images (relative path from generated md file)
            f.write(f'![{safe_prefix}](../vis_images/{src_basename})\n\n')
            f.write(f'### Generated Response:\n')
            f.write(response + '\n\n')

if __name__ == "__main__":
    main()
