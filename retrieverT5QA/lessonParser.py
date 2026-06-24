
from sesh6YA import sesh6

import time 
import answerEvaluation

# function to remove a statement 
def remove_statement(context, start_index, end_index):
    
    return context[:start_index] + context[end_index+1:]

# function that searches for statements: 
def find_SAE_statements(context): #context is whatever paragraph we are parsing 

    # define a list to store all the starting indices of each type of statement 
    index_list = []

    # find the starting indices of all the statements 
    say_index = context.find('Say, "')
    explain_index = context.find('Explain, "')
    ask_index = context.find('Ask, "')

    # only append the index to the list if it is in the string 
    # (python find method returns -1 if substring isn't in string)
    if say_index != -1:
        index_list.append(say_index)
    if ask_index != -1: 
        index_list.append(ask_index)
    if explain_index != -1: 
        index_list.append(explain_index)
    
    # return all the necessary variables to pass as arguments into the print function 
    return index_list, say_index, ask_index, explain_index

# this is the function to print the first statement 
# FUNCTION WORKS 
def print_SAE_statement(context, index_list, say_index, ask_index, explain_index):

    # this gets the first index of the first statement
    first_index = min(index_list)

    # create str type variable for type of statement 

    statement_type = ''

    # set the start and end indices of the statement

    # change current index to be the start of the actual words based on what type of statement it is
    # say and ask -- add 6 to the first index 
    if first_index == say_index:
        current_index = first_index + 6
        statement_type = 'say'
    elif first_index == ask_index:
        current_index = first_index + 6
        statement_type = 'ask'
    # explain -- add 10 to the first index 
    elif first_index == explain_index:
        current_index = first_index + 10
        statement_type = 'explain'

    # splice the context -- make it only the text after the first quotation mark
    # (so end_index isn't set to the first quotation mark)
    context = context[current_index:] # returning this context at the end 

    current_index = 0 # this sets the current index to the first index of the SPLICED context (this matters!)
    
    # find is working properly 
    end_index = context.find('"')
    end_index -= 1 # go back one index to end at the punctuation

    print("\n")

    # create question variable to store question from ask statement 
    question = ""

    # if else complex to determine how long to wait 

    # if the statement is a say or explain 
    if statement_type == 'say' or statement_type == 'explain':

        # while the current index is not at the end of the statement 
        while current_index <= end_index: 

            # print the current character 
            print(context[current_index], end='')

            # avg sec spent on character in teaching speech (140 wpm, 4.7 char/word avg, 658 char/min, 60/658 ~ 0.09)
            # time.sleep(0.09)

            # add 1 to the current index 
            current_index += 1

        # wait 3 seconds 
        time.sleep(3)

    # if the statement is an ask 
    if statement_type == 'ask': #gna need to make this go to the evaluation method 

        # while the current index is not at the end of the statement 
        while current_index <= end_index:

            # print the current character 
            print(context[current_index], end='')

            # avg sec spent on character in teaching speech (140 wpm, 4.7 char/word avg, 658 char/min, 60/658 ~ 0.09)
            # time.sleep(0.09)

            # question works 
            question = question + context[current_index]

            # add 1 to the current index 
            current_index += 1

        # get a student's answer to the question
        user_answer = input(' ')

        print('\n')
        
        # if the question has an explicit answer 
        if answerEvaluation.findQuestion_returnAnswers(question) != None:
            # evaluate the student's answer to the question using the main function in the answerEvaluation module 
            answerEvaluation.main(user_answer, question)

        # wait 3 seconds 
        time.sleep(3)

    # returning end index and new, spliced context for creating context 
    return end_index, context

       
import retrieverGenQA

# THE MAIN SHABANG
def bingo(context): 

    branch = True

    count = 0 

    # check if the passage has no statements from the get go 
    whatchaSAY = context.find('Say, "')
    whatchaASK = context.find('Ask, "')
    whatchaEXPLAIN = context.find('Explain, "')

    if whatchaASK == whatchaEXPLAIN == whatchaSAY == -1: 
        # creating a variable for the last while (that is supposed to trigger AFTER all the statements have been said)
        branch = False

    # main while loop
    while True: 

        # find the starting indices for all the statements
        index_list, say_start, ask_start, explain_start = find_SAE_statements(context)

        # if the index list is empty (means no more statements in the passage)
        if len(index_list) == 0: 
            # print new line so any questions doesn't look wierd 
            print('\n')
            break # break works

        # print the first statement 
        end_index, new_context = print_SAE_statement(context, index_list, say_start, ask_start, explain_start)

        # return a new context without the first statment (to avoid printing it endlessly)
        context = remove_statement(new_context, 0, end_index)

        count += 1
    
    # after there are no more statmements, ask if there are any questions

    while True: 

        # for if the passage had no statements ever 
        if branch == False: 
            break

        # ask if there are any questions
        anyQuestions = input('Any questions before we move onto the next section? Say Yes or No. ')

        if anyQuestions.upper() == 'YES': 
            userQuestion = input('\nWhat is your question? ')
            retrieverGenQA.answerQuestion(userQuestion)
        elif anyQuestions.upper() == 'NO':
            print('\nAlright. Since there are no more questions, we can move onto the next section.') 
            break


# THE GRAND FINALE 
from sesh6YA import sesh6

def find_context_from_id(id): 
    for i in range(len(sesh6)):
        if sesh6[i]['plot_id'] == id: 
            return sesh6[i]['plot']

context = find_context_from_id('6.1.3.2')

# bingo(context)

# # GO THROUGH LESSON 6 
# for i in range(len(sesh6)):
#     bingo(sesh6[i]['plot'])

# ask 5 questions
for i in range(5): 
    userQuestion = input('\nWhat is your question? ')
    retrieverGenQA.answerQuestion(userQuestion)


