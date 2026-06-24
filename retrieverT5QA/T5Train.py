from __future__ import print_function
from typing import List, Tuple

# tqdm displays a progress bar during training 
from tqdm import tqdm

# pytorch to deal with tensors 
import torch

# load themodel, the tokenizer, and the adam optimizer 
from transformers import PreTrainedTokenizer, T5ForConditionalGeneration, T5Tokenizer, AdamW, set_seed

# dataloader -- streamlines process of splitting data into batches 
from torch.utils.data import DataLoader
import argparse

# this is the dataset preprocessing module 
import formatDataset
# import the class from the module 
from formatDataset import Dataset

# FUNCTION TO REMOVE THE PREVIOUS RESULTS FOLDER BEFORE TRAINING
import shutil
def remove_previous_results():
    # Specify the path of the directory to be removed
    directory = "results"

    # Remove the directory and its contents
    try:
        shutil.rmtree(directory)
        print(f"Directory '{directory}' and all its contents have been removed successfully.")
    except OSError as e:
        print(f"Error: {directory} : {e.strerror}")

# this function puts all the parameters onto the cmd line, from where the train function will parse all the parameters and implement them during training 
def parse_command_line_arguments():
    # argparse is a python module to parse cmd line args 
    # ArgumentParser is a class in the argparse module; it creates a new arg parser object  
    parser = argparse.ArgumentParser(description='CLI for training T5 T2T model')

    # add all the parameters as arguments to the cmd line
    parser.add_argument('--t5_model', type=str, default="google-t5/t5-base",
                        help="What type of T5 model do you want use?")
    parser.add_argument('--batch_size', type=int, default=8, help='mini-batch size (default: 16)')
    parser.add_argument('--epochs', type=int, default=1, help='number of training epochs (default: 40)')
    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate (Adam) (default: 1e-4)')

    # each worker will handle a batch 
    # more workers parallelizes the operation 
    parser.add_argument('--workers', type=int, default= 10, help='number of working units used to load the data (default: 10)')
    parser.add_argument('--device', default='cuda', type=str, help='device to be used for computations (in {cpu, cuda:0, cuda:1, ...}, default: cpu)')
    parser.add_argument('--max_input_length', type=int, default=512, help='Maximum length of input text, (default: 512, maximum admitted: 512)')

    # for anything random, a seed of 7 is set (this is for reproducibility)
    parser.add_argument('--seed', type=int, default=7, help='Seed for random initialization (default: 7)')

    parsed_arguments = parser.parse_args()

    return parsed_arguments

import time

# Define a callable class for collate function
# this is to replace the lambda function when creating the train/validation dataset loaders 
# all the class does is just pack_minibatch the data 
class CollateFnWrapper:
    def __init__(self, dataset):
        self.dataset = dataset

    def __call__(self, data):
        return self.dataset.pack_minibatch(data)

def train(model: T5ForConditionalGeneration, 
          tokenizer: PreTrainedTokenizer, 
          optimizer: AdamW, 
          train_set: Dataset, 
          validation_set: Dataset, 
          num_train_epochs: int, 
          device: str, 
          batch_size: int, 
          max_input_length: int = 512):
    
    # remove the previous results folder 
    remove_previous_results()

    # call collate_fn on the training and validation dataset 
    train_collate_fn = CollateFnWrapper(train_set)
    validation_collate_fn = CollateFnWrapper(validation_set)
    
    # dataloader by default does NOT shuffle the data; the batches are consistent across different training runs
    # if i wanted to make the batch sizes different every run, i could input 'shuffle=True' after batch_size 
    my_trainset_dataloader = DataLoader(train_set, batch_size=batch_size,shuffle=True,
                                        num_workers=args.workers, collate_fn=train_collate_fn)
    my_validation_dataloader = DataLoader(validation_set, batch_size=batch_size,shuffle=True,
                                          num_workers=args.workers, collate_fn=validation_collate_fn)

    # start timer for training
    start = time.time()

    # set training mode on the model
    model.train()

    # model to device
    model.to(device)

    # set f1 to 0 
    f1_old: int = 0

    # define lists for train loss and validation stats after each epoch 
    train_losses = []
    validation_stats = []

    # iterate through each epoch (based on how many you set in the cmd line args)
    for epoch in range(num_train_epochs):

        # set the epoch train loss to 0 at the start of the epoch 
        epoch_train_loss = 0.

        # iterate through each set of contexts, questions, answers in the training dataset 
        # tqdm just shows a progress bar when preprocessing the train set (also does the same thing for the validation set)
        for contexts, questions, answers in tqdm(my_trainset_dataloader):

            # reset the gradient to 0 before new epcoh (WHAT DOES THIS MEAN)
            optimizer.zero_grad()

            # inputs to the model are created by combining the questions and their respective contexts
            inputs = list(map(lambda tuple: f"question:{tuple[0]}  context:{tuple[1]}", zip(questions, contexts)))

            # the input is encoded by a) tokenizing it -- converting it into tokens (words/subwords) where each token is represented by a unique integer ID and b) returning it as a pytorch tensor 
            # the tokenizer automatically pads each sequence to the max length 
            # if sequences are of variable lengths, it makes it harder for the model to process the batches efficiently 
            encoded_inputs = tokenizer(inputs,
                                    padding="longest",
                                    max_length=max_input_length,
                                    truncation=True,
                                    return_tensors="pt")
            
            # same process for encoding is applied to answers (targets)
            encoded_targets = tokenizer(answers,
                                    padding="longest",
                                    max_length=max_input_length,
                                    truncation=True,
                                    return_tensors="pt")

            # attention masks are used to help the model distinguish between padding tokens and actual tokens (that represent words)
            # padding tokens have an attention_mask = 0, while tokens that represent words from the question/context have an attention_mask of 1 
            # thus, when the transformer is using the attention mechanism (to compute attention scores between tokens), the attention_mask will 'mask' the padding tokens so that the model only focuses on the relevant question/context to answer the question 
            input_ids, attention_mask = encoded_inputs.input_ids, encoded_inputs.attention_mask

            # also, if you were wondering where the attention_masks came from, the tokenizer automatically creates attention masks when it is tokenizing the input 

            # the answers are encoded 
            # THIS IS THE ENCODER PART OF THE T5 TRANSFORMER 
            encoded_targets = encoded_targets.input_ids

            # in encoding, answers were padded with extra tokens to make them the same length as each other 
            # this code replaces the padding token ids with -100, which means that they will be ignored when loss is calculated
            encoded_targets[encoded_targets == tokenizer.pad_token_id] = -100

            # PUTTING EVERYTHING TO THE GPU (input ids -- questions/contexts, targets -- answers, and the attention masks for the input ids)
            input_ids = input_ids.to(device)
            encoded_targets = encoded_targets.to(device)
            attention_mask = attention_mask.to(device)

            # THE DECODER WILL MAKE PREDICTIONS -- SPECIFICALLY, IT WILL PREDICT THE NEXT TOKEN IN THE SEQUENCE 
            # the model just trains on the input ids, attention mask, and answer, and outputs 
            # THE FORWARD PASS; THIS IS WHERE THE LOGITS ARE CALCULATED 
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=encoded_targets)

            # attention scores are basically how important a token/word is to answer the question
            # the model computes attention scores for each token to determine which words will help it the most when answering the question 


            # get the loss (part of the output)
            '''

            What exactly is the output?

            Model outputs logits
                A logit is basically a confidence score; higher = the model has high confidence that this token will be next in the sequence (and the opposite for a lower logit
                Logits are the raw prediction that the model outputs after its last, output layer
            Softmax converts logits into probability distribution
                all between 0 & 1, all add up to 1
            Whichever has the highest probability, model will make that token the next in the output sequence (THE ANSWER) 

            AKA Higher logits indicate higher likelihoods for tokens to be selected next in the sequence.

            '''
            loss = outputs.loss
            
            '''
            a gradient is a vector that points in the direction of the greatest rate of increase of a function -- the gradient points in the direction to INCREASE the loss function (BAD)
            AKA how much and in what direction a parameter should be adjusted to minimize its loss -- the parameter is adjusted in the OPPOSITE direction of the gradient 
            
            '''

            # backward propagation -- layer by layer 
            # this specific line computes the gradient for each parameter of them model 
            # it does this using the chain rule of calculus; HAVE NO IDEA WHAT THE HECK THAT IS HAHAHAH
            loss.backward()

            # this is the specific line of code that updates the parameters based on the loss 
            optimizer.step()

            # calculate the training loss for the epoch by taking the average loss (between each predicted token and the target token) and multiplying that by the batch size 
            epoch_train_loss += loss.item() * batch_size
        print(f"epoch={epoch + 1}/{num_train_epochs}")
        print(f"\t Train loss = {epoch_train_loss/len(train_set):.4f}")

        train_losses.append(f"Epoch {epoch + 1}/{num_train_epochs}: Train loss = {epoch_train_loss/len(train_set):.4f}")    

        # VALIDATION PART 
        model.eval()
        with torch.no_grad():
            model_predictions_encoded = []
            target_encoded = []
            for contexts, questions, answers in tqdm(my_validation_dataloader):
                inputs = list(map(lambda tuple: f"question: {tuple[0]}  context:{tuple[1]}", zip(questions, contexts)))
                encoded_inputs = tokenizer(inputs,
                    padding="longest",
                    max_length=max_input_length,
                    truncation=True,
                    return_tensors="pt")
                encoded_targets = tokenizer(answers,
                    padding="longest",
                    max_length=max_input_length,
                    truncation=True,
                    return_tensors="pt")
                encoded_inputs, attention_mask = encoded_inputs.input_ids, encoded_inputs.attention_mask
                encoded_targets = encoded_targets.input_ids

                # PUTTING EVERYTHING TO THE GPU 
                encoded_inputs = encoded_inputs.to(device)
                encoded_targets = encoded_targets.to(device)
                attention_mask = attention_mask.to(device)

                model_predictions = model.generate(
                    input_ids=encoded_inputs, attention_mask=attention_mask)

                model_predictions_encoded += model_predictions.tolist()
                target_encoded += encoded_targets.tolist()
        f1, exact_match = validation_set.evaluate(model_predictions_encoded, target_encoded)
        validation_stats.append(f"Epoch {epoch + 1}/{num_train_epochs}: Validation F1 = {f1:.2f}, EM = {exact_match:.2f}")

        print(f"\t Validation F1 = {f1:.2f}, EM = {exact_match:.2f}")
        
        

        # TO SAVE THE BEST F1
        # if the f1 for the current epoch is better than the last one 
        if f1 > f1_old:

            # save the current model (that has the *current best f1 score)
            model.save_pretrained(f'results/{model.name_or_path}/model/best-f1')
            tokenizer.save_pretrained(f'results/{model.name_or_path}/tokenizer/best-f1')

            # set the old f1 to the current f1 (for future epochs) 
            f1_old = f1

        # early stopping variables (NEED TO MAKE WORK)
        temp_f1_best: int = 0
        temp_f1_bad: int = 0
        big_bad_f1: int = 0

        # # EARLY STOPPING WITH PATIENCE OF 3
        # # if the current f1 is worse than the last one 
        # if f1 < f1_old: 

        #     # save the old f1 (which is better than the current) as the *temporary best f1 
        #     f1_old = temp_f1_best # this variable will store the best f1 

        #     f1 = temp_f1_bad # this temp variable is the one that stores the bad f1 

        #     # if the current f1 is worse than the last one 
        #     if f1 < temp_f1_bad: 

        #         f1 = temp_f1_bad # this temp variable is the one that stores the next bad f1  

        #         temp_f1_bad = big_bad_f1

        #         if f1 < temp_f1_bad: 

        #             f1 = temp_f1_bad # this temp variable is the one that stores the next bad f1  

        # every 10 epochs, save themodel 
        # if (epoch + 1) % 10 == 0:
            # model.save_pretrained(f'results/{model.name_or_path}/model/checkpoint-{epoch + 1}')
            # tokenizer.save_pretrained(f'results/{model.name_or_path}/tokenizer/checkpoint-{epoch + 1}')
        model.train()

    # print train loss and validation stats for each epoch after entire process ends 
    print('TRAINING STATS:')
    print('\n')
    for i in range(len(train_losses)): 
        print(train_losses[i])
        i+=1

    print('\n')
    print('VALIDATION STATS:')
    print('\n')
    for j in range(len(validation_stats)): 
        print(validation_stats[j])
        j+=1

    # end timer
    end = time.time()

    # print total time taken in minutes 
    print(f'{(end-start)/60:.2f} minutes')


if __name__ == '__main__':
    args = parse_command_line_arguments()

    for k, v in args.__dict__.items():
        print(k + '=' + str(v))

    # Set seed
    set_seed(args.seed)

    from sesh6YAQuestions import PEERS_data

    # Load the dataset
    _data = PEERS_data

    # already specified model and tokenizer in args 
    model = T5ForConditionalGeneration.from_pretrained(args.t5_model)
    tokenizer = T5Tokenizer.from_pretrained(args.t5_model, legacy=False)

    # creating the optimizer
    # the optimizer is what actually updates the parameters (weights and biases of the model) after calculating the loss; specifically, how much each parameter was responsible for the loss 
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # create the trainset and validation set 
    # tokenize the data
    # parse it; create a datapoint for each unique answer to the same question 
    myTrain_set = Dataset(_data["train"], tokenizer,
                        parser=formatDataset.DatasetMap.sessionSix)
    myValidation_set = Dataset(
        _data["validation"], tokenizer, parser=formatDataset.DatasetMap.sessionSix)

    train(model=model,
          tokenizer=tokenizer,
          optimizer=optimizer,
          train_set=myTrain_set,
          validation_set=myValidation_set,
          num_train_epochs=args.epochs,
          device=args.device,
          batch_size=args.batch_size,
          max_input_length=args.max_input_length)
