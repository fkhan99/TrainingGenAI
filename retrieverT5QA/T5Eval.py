from __future__ import print_function
from tqdm import tqdm
import torch
from datasets import load_dataset
from transformers import T5ForConditionalGeneration, T5Tokenizer
from torch.utils.data import DataLoader 
import argparse
from formatDataset import Dataset
import formatDataset
from sesh6YAQuestions import PEERS_data

# Define a callable class for collate function
class CollateFnWrapper:
    def __init__(self, dataset):
        self.dataset = dataset

    def __call__(self, data):
        return self.dataset.pack_minibatch(data)

dataset_instruction = {
    "sessionSix": {
        "parser": formatDataset.DatasetMap.sessionSix,
        "test_set": "test"
    }
}

def parse_command_line_arguments():
    parser = argparse.ArgumentParser(
        description='CLI for evaluating T5 T2T model')

    # use model/tokenizer from training that had best f1 score 
    parser.add_argument('--t5_model', type=str, default="results/google-t5/t5-base/model/best-f1",
                        help="What type of T5 model do you want use?")
    parser.add_argument('--t5_tokenizer', type=str, default="results/google-t5/t5-base/tokenizer/best-f1",
                        help="What type of T5 tokenizer do you want use?")
    parser.add_argument('--batch_size', type=int, default=4,
                        help='mini-batch size (default: 4)')
    parser.add_argument('--workers', type=int, default=10,
                        help='number of working units used to load the data (default: 10)')
    parser.add_argument('--device', default='cuda', type=str,
                        help='device to be used for computations (in {cpu, cuda:0, cuda:1, ...}, default: cpu)')
    parser.add_argument('--max_input_length', type=int, default=512,
                        help='Maximum length of input text, (default: 512, maximum admitted: 512)')
    parser.add_argument('--seed', type=int, default=7,
                        help='Seed for random initialization (default: 7)')

    parsed_arguments = parser.parse_args()
    return parsed_arguments

if __name__ == '__main__':
    args = parse_command_line_arguments()

    for k, v in args.__dict__.items():
        print(k + '=' + str(v))

    _data = PEERS_data
        
    model = T5ForConditionalGeneration.from_pretrained(args.t5_model)
    tokenizer = T5Tokenizer.from_pretrained(args.t5_tokenizer)
    
    _test_set = Dataset(_data["test"], tokenizer, parser=dataset_instruction["sessionSix"]["parser"])
    collate_fn = CollateFnWrapper(_test_set)
    
    my_testset_dataloader = DataLoader(_test_set, batch_size=args.batch_size,shuffle=True, num_workers=args.workers, collate_fn=collate_fn)
    
    device = args.device
    model.to(device)

    model.eval()
    with torch.no_grad():
        model_predictions_encoded = []
        target_encoded = []
        for contexts, questions, answers in tqdm(my_testset_dataloader):
            inputs = list(map(lambda tuple: f"question: {tuple[0]}  context:{tuple[1]}", zip(questions, contexts)))
            encoded_inputs = tokenizer(
                inputs,
                padding="longest",
                max_length=args.max_input_length,
                truncation=True,
                return_tensors="pt",
            )
            encoded_targets = tokenizer(
                answers,
                padding="longest",
                max_length=args.max_input_length,
                truncation=True,
                return_tensors="pt",
            )
            encoded_inputs, attention_mask = encoded_inputs.input_ids, encoded_inputs.attention_mask
            encoded_targets = encoded_targets.input_ids

            encoded_inputs = encoded_inputs.to(device)
            encoded_targets = encoded_targets.to(device)
            attention_mask = attention_mask.to(device)
            model_predictions = model.generate(
                input_ids=encoded_inputs, attention_mask=attention_mask)

            model_predictions_encoded += model_predictions.tolist()
            target_encoded += encoded_targets.tolist()
            
    f1, exact_match = _test_set.evaluate(model_predictions_encoded, target_encoded)
    print(f"\t F1 = {f1:.2f}, EM = {exact_match:.2f}")
