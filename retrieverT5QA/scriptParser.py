

# general function to extract phrase given context and 
def phrase_finder(context: str, start_character: int, end_character: int):     

    # create an empty string for the phrase -- whether its a question or an answer 
    phrase = ''

    # create current and end index from parameters 
    current_index = start_character
    end_index = end_character

    # while the current index is not at the end of the statement 
    while current_index <= end_index:

        # add the current character to question 
        phrase = phrase + context[current_index]

        # add 1 to the current index 
        current_index += 1

    # create a new context 
    context = context[(end_index+2):]

    # return the complete phrase at the end 
    return phrase, context 

# function that searches for question start: 
# labelled = dataset with all labeled and sectioned passages
# i = for loop iterable 
def main(context, data, i, keys, questionCounter): #context is whatever paragraph we are parsing 

    '''
    context: the plot 
    data: the train key in the PEERS_data dictionary 
    keys: the keys for each dictionary that contains a question
    questionCounter: for question id 
    
    '''


    # set a variable for the while loop 
    run = True 

    # while we still haven't found the right question 
    while run == True: 

        # find the starting index of first question in the context 
        # THIS IS THE INDEX OF THE 'A' AT THE BEGINNING OF ASK 
        question_start_index = context.find('Ask, "')

        # if there are no more questions in the context 
        if question_start_index == -1: 
            # quits the while loop 
            run = False

        # adjust the starting index based on the (ask, ")
        # THIS IS THE FIRST CHARACTER OF THE ACTUAL QUESTION; NOT THE QUOTATION MARK THAT PRECEDES THE QUESTION 
        current_index = question_start_index + 6

        # MAKE THE CONTEXT START AT THE FIRST CHARACTER OF THE QUESTION 
        # THIS IS TO REMOVE THE FIRST QUOTATION MARK, SO THAT IT DOESN'T MESS UP THE EFFORT TO FIND THE QUOTATION AT THE END OF THE QUESTION 
        context = context[current_index:] 

        ### creating a range of indices (after the end of the question) in which the beginning of the answer should be
        
        # the starting index is the ending quote of the question 
        start_range_index = context.find('"')

        # create a range of 10 by making the end of the range 10 indices after the start 
        end_range_index = start_range_index + 10 

        # find answer singular and plural in the context 
        potentialAnswer = context.find("Answer: ")
        potentialAnswers = context.find("Answers: ")

        # if the answer is within the range -- meaning the question corresponds with the answer 
        if start_range_index < potentialAnswer < end_range_index: 
            
            # find the index of the question mark
            questionMarkIndex = context.find('?')

            # use phrase finder to return the question (and the new context without the question)
            question, context = phrase_finder(context, 0, questionMarkIndex)

            # find the start of the answer -- WE HAVE TO DO THIS AGAIN BECAUSE CALLING PHRASE FINDER FOR THE QUESTION CHANGED THE CONTEXT 
            answerStartIndex = context.find('Answer: ') + 8 # THIS IS THE FIRST CHARACTER OF THE ANSWER 

            # FIND THE INDEX OF THE PERIOD THAT ENDS THE ANSWER 
            periodIndex = context.find('.')

            # RETURN THE ANSWER AND SPLICED CONTEXT BY CALLING PHRASE FINDER 
            answer, context = phrase_finder(context, answerStartIndex, periodIndex)

            # create a dict for this entry
            dict = {}

            # create a list to store the answer (how the data needs to be formatted)
            answers = []
            answers.append(answer)

            # THE DICTIONARY PART 
            values = []

            # 1. the question 
            values.append(answer)
            # 2. no answer 
            values.append('False')
            # 3. question
            values.append(question)
            # 4. question_id
            values.append(questionCounter)
            # 5. title
            values.append(allSessions[i]['title'])
            # 6. title
            values.append(allSessions[i]['plot_id'])
            # 7. title
            values.append(allSessions[i]['plot'])

            # dynamically assign key-value pairs using a loop
            for i in range(len(keys)):
                dict[keys[i]] = values[i]

            # append the dictionary to the data list 
            data.append(dict)
            
            # add 1 to question counter 
            questionCounter += 1

        # if the answer is within the range -- meaning the question corresponds with the answer 
        elif start_range_index < potentialAnswers < end_range_index: 
            
            # find the index of the question mark
            questionMarkIndex = context.find('?')

            # use phrase finder to return the question (and the new context without the question)
            question, context = phrase_finder(context, 0, questionMarkIndex)

            # find the start of the answer -- WE HAVE TO DO THIS AGAIN BECAUSE CALLING PHRASE FINDER FOR THE QUESTION CHANGED THE CONTEXT 
            answerPluralStartIndex = context.find('Answers: ') + 8 # THIS IS THE FIRST CHARACTER OF THE ANSWER 

            # FIND THE INDEX OF THE PERIOD THAT ENDS THE ANSWER 
            periodIndex = context.find('.')

            # RETURN THE ANSWER AND SPLICED CONTEXT BY CALLING PHRASE FINDER 
            answer, context = phrase_finder(context, answerPluralStartIndex, periodIndex)
        
            # THE DICTIONARY PART 

            # create a dict for this entry
            dict = {}

            # create a list for the key values 
            values = []

            # 1. the question 
            values.append(answer)
            # 2. no answer 
            values.append('False')
            # 3. question
            values.append(question)
            # 4. question_id
            values.append(questionCounter)
            # 5. title
            values.append(allSessions[i]['title'])
            # 6. title
            values.append(allSessions[i]['plot_id'])
            # 7. title
            values.append(allSessions[i]['plot'])

            # dynamically assign key-value pairs using a loop
            for i in range(len(keys)):
                dict[keys[i]] = values[i]

            # append the dictionary to the data list 
            data.append(dict)
            
            # add 1 to question counter 
            questionCounter += 1

        else: # no explicit answer in text 
            # create a new context that doesn't include the question that was just found (cuz it doesn't have an answer)
            # START RANGE + 1 TO MAKE SURE THAT ENDING QUOTATION MARK OF FIRST QUESTION IS ALSO REMOVED FROM CONTEXT 
            context = context[(start_range_index + 1):]
            
    # return all the necessary variables to pass as arguments into the print function 
    return data, questionCounter

# import the labeled passages 
from retrieverT5QA.labelled import allSessions 

# THIS WILL STORE ALL OF THE QUESTIONS FOR NOW 
dataset = []

# the keys
keys  = ["answers", "no_answer", "question", "question_id", "title", 'plot_id', 'plot']

# start at question id 48 cuz thats what session 6 ended on 
questionCounter = 48

# for loop to iterate through all the sessions and create datapoints for each question/answer set 
for i in range(len(allSessions)): 
    # return data and questionCounter cuz those are the ones that need to be updated after every iteration 
    data, questionCounter = main(allSessions[i]['plot'], dataset, i, keys, questionCounter)

# check the length of the dataset afterwards 
print(len(dataset))

# print the first datapoint of the dataset 
print(dataset[0])




