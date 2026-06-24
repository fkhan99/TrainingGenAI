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
from torch import Tensor
device = 'cuda' 
from sentence_transformers import SentenceTransformer, util

# works 
def findQuestion_returnAnswers(currentQuestionID): 
    for i in range(len(PEERS_data['train'])): 
        if PEERS_data['train'][i]['question_id'] == currentQuestionID:
            return PEERS_data['train'][i]['answers']

# works 
def computeSimilarity(text1: str, text2: str):

    # load the sentence transformer 
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    # putting model on gpu 
    model.to(device)

    # make embeddings for both sentences 
    embedding_1: Tensor = model.encode(text1, convert_to_tensor=True)
    embedding_2: Tensor = model.encode(text2, convert_to_tensor=True)

    # compute similarity between embeddings 
    similarity = util.pytorch_cos_sim(embedding_1, embedding_2)[0][0].item()

    # return the similarity
    return similarity

# works 
def getBestAnswer(userAnswer, answers): 

    # list to store multiple answer similarity scores 
    answerScoresList = []

    if len(answers) > 1: 
        for answer in answers: 
            answerScoresList.append(computeSimilarity(userAnswer, answer))
        
        print(max(answerScoresList))


def main(currentlyAskedQuestionID): 

    user_answer = input(PEERS_data['train'][int(currentlyAskedQuestionID) - 1]['question'])

    answers = findQuestion_returnAnswers(currentlyAskedQuestionID)

    highestSimilarity = getBestAnswer(user_answer, answers)

    if highestSimilarity > 0.9: 
        print("That is correct!")
    elif 0.5 <= highestSimilarity < 0.9: 
        print(f"That is partially correct. The correct answer was: {answers[0]}.")
    elif highestSimilarity < 0.5: 
        print(f"That is incorrect. The correct answer was: {answers[0]}.")

ID = '1'

main(ID)





