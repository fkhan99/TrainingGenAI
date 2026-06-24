# -*- coding: utf-8 -*-
"""
Created on Tue Jul  9 14:03:43 2024

@author: iCELS
"""
from  transformers  import  AutoTokenizer, AutoModelWithLMHead

model_name = "MaRiOrOsSi/t5-base-finetuned-question-answering"

# all native huggingface syntax; just need to change model name 
tokenizer = AutoTokenizer.from_pretrained(model_name,use_fast=False)

# set model head 
model = AutoModelWithLMHead.from_pretrained(model_name)

# question and context 
question = "What are the steps for joining a group conversation?"
context = '''Steps for Joining Group Conversations Say, "Those were the steps for starting an individual conversation. Who can tell us what the steps are for joining group conversations?" 1. Listen to the conversation 2. Watch from a distance 3. Use a prop 4. Identify the topic 5. Find a common interest 6. Move closer 7. Wait for a pause 8. Mention the topic 9. Assess interest i. Are they talking to me? ii. Are they looking at me? iii. Are they facing me? 1. Did they open the circle or close the circle? 10. Introduce yourself (if they are interested)'''

# the rest 
input = f"question: {question} context: {context}"
encoded_input = tokenizer([input],
                             return_tensors='pt',
                             max_length=4096,
                             truncation=True)
output = model.generate(input_ids = encoded_input.input_ids,
                            attention_mask = encoded_input.attention_mask)
output = tokenizer.decode(output[0], skip_special_tokens=True)

# the model's answer 
print(output)

