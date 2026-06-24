from collections import Counter
from typing import List, Tuple
import datasets
import transformers
import torch
from tqdm import tqdm


class DatasetMap():
    @staticmethod

    # this function creates a separate datapoint for each answer to the same question 
    def sessionSix(example):
        nr_answer = len(example["answers"])
        return [example["plot"]]*nr_answer, [example["question"]]*nr_answer, [answer if len(answer) > 0 else "" for answer in example["answers"]]


class Dataset(torch.utils.data.Dataset):
    def __init__(self, dataset, tokenizer, parser=None):
        """Constructor for Dataset class
        Args:
            dataset
            tokenizer: HuggingFace Tokenizer

        Raises:
            Exception: if two between questions, answers and contexts have different length it will raise an exception
        """
        self.tokenizer = tokenizer
        self.questions: List[str] = []
        self.answers: List[str] = []
        self.contexts: List[str] = []

        # this formats the dataset -- creates a separate list for the contexts, questions, and answers 
        for row in tqdm(dataset):
            _contexts, _questions, _answers = parser(row)

            self.contexts += _contexts
            self.questions += _questions
            self.answers += _answers

        # the lengths of each list must be the same (remember, each answer will be its own datapoint)
        if len(self.questions) != len(self.answers) or len(self.questions) != len(self.contexts):
            raise Exception(
                "something wrong while building the dataset: questions, contexts and answers result in different dimensions")

        self.item_count: int = len(self.questions)

    def __len__(self):
        """Magic method over-ride for class lenght evaluation

        Returns:
            int: lenght of the object 
        """
        return self.item_count

    def __getitem__(self, index: int):
        """Magic method over-ride for class getitem method

        Args:
            index (int): index for identify question-context and answer example

        Returns:
            Tuple(str,str,str): (Context, Question, Answer)
        """
        return self.contexts[index], self.questions[index], self.answers[index]

    # this function 
    def pack_minibatch(self, data: List[Tuple[str, str]]):
        """Pack mini-batch function

        Args:
            data (Tuple[List[str],List[str],List[str]]): (Contexts, Questions, Answers)

        Returns:
            Tuple[List[str],List[str],List[str]]: (Contexts, Questions, Answers)
        """
        return zip(*data)

    # function to calculate the exact match score 
    def __exact_match_score(self, prediction, ground_truth):
        """_summary_

        Args:
            prediction (_type_): _description_
            ground_truth (_type_): _description_

        Returns:
            _type_: _description_
        """

        # exact match if ground truth is perfectly equal to the prediction 

        # if the length of the actual answer and the prediction are the same 
        if len(ground_truth) == len(prediction):

            # if the tokens are the same 
            if all(token1 == token2 for token1, token2 in zip(ground_truth,prediction)):

                # return 1
                return 1
            
        # else return 0 (not an exact match)
        return 0

    # function to calculate the f1 score 
    def __f1_score(self, prediction_tokens, ground_truth_tokens):
        """_summary_

        Args:
            prediction (_type_): _description_
            ground_truth (_type_): _description_

        Returns:
            _type_: _description_
        """

        # this line calculates how many tokens the prediction and the ground truth share 
        common = Counter(prediction_tokens) & Counter(ground_truth_tokens)

        # returns the number of tokens they share 
        num_same = sum(common.values())

        # if they share 0 tokens, return 0 tokens 
        if num_same == 0:
            return 0
        
        # precision: ratio of common tokens to number of prediction tokens 
        # AKA, precision is how many of the predicted tokens are correct 
        precision = 1.0 * num_same / len(prediction_tokens)

        # recall: ratio of common tokens to number of ground truth (actual answer) tokens
        # AKA, recall is how many of the actual tokens are predicted correctly 
        recall = 1.0 * num_same / len(ground_truth_tokens)

        # calculate the f1 
        f1 = (2 * precision * recall) / (precision + recall)
        return f1

    # this is the function that you call to get both the f1 and EM scores (it has both functions nested inside)
    def evaluate(self, predictions, gold_answers):
        """_summary_

        Args:
            predictions (_type_): _description_
            gold_answers (_type_): _description_

        Returns:
            _type_: _description_
        """

        # set both the f1 and EM score to 0 at the start 
        f1 = exact_match = 0

        for ground_truths, prediction in tqdm(zip(gold_answers, predictions)):
            # Remove the padding tokens -- we don't count them because they weren't initally part of the question/context/answer 
            tokens_to_remove = {
                self.tokenizer.pad_token_id,
                self.tokenizer.eos_token_id,
                self.tokenizer.bos_token_id,
                self.tokenizer.cls_token_id,
                self.tokenizer.sep_token_id,
                self.tokenizer.mask_token_id
            }

            # get all the predicted tokens 
            prediction = list(filter(lambda token: token not in tokens_to_remove, prediction))

            # get all the ground truth tokens 
            ground_truths = list(filter(lambda token: token not in tokens_to_remove, ground_truths))

            # calculate the f1 score 
            f1 += self.__f1_score(prediction, ground_truths)

            # calculate the EM score 
            exact_match += self.__exact_match_score(prediction, ground_truths)

        # returns the f1 and EM scores as percentages relative to the number of prediction tokens 
        # AKA, all scores are percentages, where higher is better 
        return 100*f1/len(predictions), 100*exact_match/len(predictions)