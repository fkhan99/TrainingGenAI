# how the model evaluates answers 

'''
1. model queries database for answers
2. user gives answer 
3. compute similarity between model answer and user answer 
4. determine threshold for whether correct, partially correct, or incorrect
- if partially correct or incorrect, model will output the full answer 

if multiple answers
- compute similarity between user answer and each answer
- do threshold by taking highest computed similarity score 

NOTE TO FUTURE FARHAN: NEED TO FIGURE OUT WHAT TO DO WHEN THERE ARE MULTIPLE ANSWERS THAT MAKE UP THE RIGHT ANSWER FOR A QUESTION 

'''

from sesh6YAQuestions import PEERS_data
device = 'cuda' 
from sentence_transformers import SentenceTransformer, SimilarityFunction

# list of subsets of data in PEERS data 
subsetList = ['train', 'validation', 'test']

# function to find a question and return its explicit answers if it has them 
def findQuestion_returnAnswers(currentQuestion): 

    # this variable will be used to signal if the question has no explicit answers 
    tree = 0

    # iterate through train, validate, test 
    for subset in subsetList:
        # iterate through each specific subset of data 
        for i in range(len(PEERS_data[subset])): 
            # if the question matches up 
            if PEERS_data[subset][i]['question'] == currentQuestion: 
                # return the proper answers 
                return PEERS_data[subset][i]['answers']
            else: 
                # tree is a variable 
                tree = 1

        if tree == 1: 
            # to signal question has no explicit answers 
            return None

# works 
# compute the semantic similarity between two strings 
def computeSimilarity(text1: str, text2: str):

    # load the sentence transformer 
    # computes similarity using cosine similarity 
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", similarity_fn_name=SimilarityFunction.COSINE)

    # putting model on gpu 
    model.to(device)

    # make embeddings for both sentences 
    embedding_1 = model.encode(text1)
    embedding_2 = model.encode(text2)

    # compute similarity between embeddings 
    # default is cosine similarity 
    similarity = model.similarity(embedding_1, embedding_2)

    # return the similarity
    return similarity

import bertSNLI

# works
# return the highest similiarity score if a function has multiple answers 
def getBestAnswer(userAnswer, answers): 

    # variable to determine if any of the user answers returns entailment -- for now it is 0 (indicating that there is NO entailment)
    veracity = 0

    # list to store multiple answer similarity scores 
    answerScoresList = []

    # iterate through all the correct answers 
    for answer in answers: 
        # compute the predicted relationship between user and correct answer using BERT SNLI
        prediction = bertSNLI.check_similarity(userAnswer, answers[0])
        # if a prediction returns entailment 
        if prediction == "entailment": 
            # set veracity to 1 
            veracity = 1

    # return veracity
    return veracity 

# the main function 
def main(user_answer, currentlyAskedQuestion): 

    # get the answers to the question just asked by the facilitator 
    answers = findQuestion_returnAnswers(currentlyAskedQuestion)

    # get the highest similarity score out of all the answers 
    veritasium = getBestAnswer(user_answer, answers)

    # THRESHOLDING    
    # correct 
    if veritasium == 1: 
        print("That is correct!")
    # partially correct/incorrect 
    else: 
        print(f"That is incorrect. The correct answer is: {answers[0]}.")
    








