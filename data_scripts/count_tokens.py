import glob
from tqdm.auto import tqdm
import os
from transformers import AutoTokenizer
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
# from functools import compose
ROOT='/Users/jacklishufan/Downloads/08_23_21_27/'
files = glob.glob(os.path.join(ROOT,'*/*.txt'))
def parse_sections(text: str):
    """
    Given a string with the format:
    
    Input Images:
    <something>
    ------------Input:
    <something>
    ------------Output:
    <something>
    ------------
    
    Returns a tuple: (input_images, input_text, output_text)
    """
    try:
        # Split into sections
        parts = text.split("------------Input:")
        input_images = parts[0].replace("Input Images:", "").strip()
        
        parts2 = parts[1].split("------------Output:")
        input_text = parts2[0].strip()
        
        output_text = parts2[1].replace("------------", "").strip()
        
        return input_images, input_text, output_text
    except Exception as e:
        raise ValueError(f"String format not valid: {e}")


# class Counter:
#     def __init__(self):
#         self.data = {}
#         self.data_list = {}
        
#     def add(self, key, count):
#         if key not in self.data:
#             self.data[key] = 0
#             self.data_list[key] = []
#         self.data_list[key].append(count)
#         self.data[key] += count
        
    
#     def report(self):
#         for key, count in self.data.items():
#             print(f"{key}: {count}")
            
#     def get_list(self, key):
#         return self.data_list.get(key, [])
    
#     def report_mean(self, total_files):
#         for key, count in self.data.items():
#             print(f"{key} mean: {count / total_files:.2f}")

tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-270m")
all_data = []

for file in tqdm(files):
    with open(file, 'r') as f:
        text = f.read()
    task_name = os.path.basename(os.path.dirname(file))
    # breakpoint()
    input_images, input_text, output_text = parse_sections(text)
    input_text_tokens = len(tokenizer(input_text)['input_ids'])
    output_text_tokens = len(tokenizer(output_text)['input_ids'])
    # breakpoint()
    payload = {
        'task_name': task_name,
        # 'input_images': input_images,
        # 'input_text': input_text,
        # 'output_text': output_text,
        'input_text_tokens': input_text_tokens,
        'output_text_tokens': output_text_tokens,
        'num_images': len(input_images.split(',')),
    }
    all_data.append(payload)

df = pd.DataFrame(all_data)
num_rounds = df.groupby('task_name').size()
# histgram of num_rounds
plt.hist(num_rounds.tolist())
plt.title('Histogram of Number of Rounds per Task')
plt.xlabel('Number of Rounds')
plt.ylabel('Frequency')
plt.savefig('num_rounds_histogram.png')

# print sum of input_text_tokens and output_text_tokens per task_name
print('----total tokens----')
print(df[['input_text_tokens', 'output_text_tokens','num_images']].sum())
print('----avg tokens per request----')
print(df[['input_text_tokens', 'output_text_tokens','num_images']].sum() // len(df))
print('----avg tokens per task----')
print(df[['input_text_tokens', 'output_text_tokens','num_images']].sum() // len(df.task_name.unique()))
print('----avg tokens per round----')
# breakpoint()
# plot cumulativedistribution function of total tokens per task
total_tokens = df['input_text_tokens'] + df['output_text_tokens']
total_tokens_per_task = total_tokens.groupby(df['task_name']).sum()
sorted_tokens = total_tokens_per_task.sort_values()
cdf = sorted_tokens.cumsum() / sorted_tokens.sum()
# breakpoint()
price_per_1k_input = 0.002500
price_per_1k_output = 0.015000
price_per_call = 0.0018

total_price = (total_tokens_per_task * price_per_1k_input / 1000 + total_tokens_per_task * price_per_1k_output / 1000 + num_rounds * price_per_call).sum()
print('----estimated price per task----')
print(total_price / len(df.task_name.unique()))
print('----estimated total price----')
print(total_price)
plt.figure(figsize=(12, 6))
plt.plot(np.linspace(0,1,len(cdf)), cdf.values)
plt.title('CDF of Total Tokens per Task')
plt.xlabel('Task Name')
plt.ylabel('Cumulative Distribution Function')
plt.xticks(rotation=90)


plt.savefig('total_tokens_cdf.png')