from transformers import AutoModelWithLMHead, AutoTokenizer
import torch 

tokenizer = AutoTokenizer.from_pretrained("tuner007/t5_abs_qa")
model = AutoModelWithLMHead.from_pretrained("tuner007/t5_abs_qa")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

def get_answer(question, context):
    input_text = "context: %s <question for context: %s </s>" % (context,question)
    features = tokenizer([input_text], return_tensors='pt')
    out = model.generate(input_ids=features['input_ids'].to(device), attention_mask=features['attention_mask'].to(device))
    print(tokenizer.decode(out[0]))

context = '''• Say, "One way for young adults to make new friends is by talking to the people they're trying to get to know better. Young adults are often given advice about how to do this. Unfortunately, the advice they get is often wrong." Ask, "What are most young adults told to do to meet new groups of people?" Answers: Just be yourself; go up and talk to them; go up and introduce yourself; go up and say "hi." • Say, "Imagine what that would look like." Ask, "What will people think of me if I go up and say 'hi' and introduce myself for no reason?" Answers: They'll think that's odd and random; they'll think you're weird." • Explain, "Instead, we need to follow very specific steps for entering group conversations. These are not the steps we follow for joining conversations with people we already know well. With good friends we can just walk up and say hello. These are the steps we use for entering group conversations with people we either don't know or only know slightly."
''' 

question = "What are most young adults told to do to meet new groups of people?"
# get_answer(question, context)