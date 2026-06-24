import evaluate 
from sesh6YAQuestions import PEERS_data
device = 'cuda' 
from sentence_transformers import SentenceTransformer, SimilarityFunction
import retrieverT5QA.bertSNLI as bertSNLI

# compute the semantic similarity between two strings 
def miniLLM(text1: str, text2: str):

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
    print(f'{(similarity.item()*100):.2f}%') 



def googleBLEU(text1: str, text2: str): 

    google_bleu = evaluate.load("google_bleu")
    result = google_bleu.compute(predictions=[text1], references=[[text2]])

    print(f"{(result['google_bleu']*100):.2f}%")



# What will people think of me if I go up and say 'hi' and introduce myself for no reason?

# predicted answer 
text1 = "They'll think that you're riding a bicycle."

# correct answer 
text2 = "They'll think that you're weird."

# print("mini llm: ")
# miniLLM(text1, text2)

# print("\n google bleu: ")
# googleBLEU(text1, text2)

print("bert snli: ")
bertSNLI.check_similarity(text1, text2)