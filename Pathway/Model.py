import faiss
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from transformers import T5Tokenizer, T5ForConditionalGeneration
import pathway as pw

faiss_index_path = '/content/drive/MyDrive/faiss_index_pdfs_non_papers.bin'
index_training = faiss.read_index(faiss_index_path)

faiss_index_path_random = '/content/drive/MyDrive/faiss_index_papers.bin'
index_random = faiss.read_index(faiss_index_path_random)

model_name = "t5-small"
tokenizer = T5Tokenizer.from_pretrained(model_name)
t5_model = T5ForConditionalGeneration.from_pretrained(model_name)

def extract_embeddings(index, total_papers):
    embeddings = []
    for i in range(total_papers):
        embedding = index.reconstruct(i)
        embeddings.append(embedding)
    return np.array(embeddings)

training_embeddings = normalize(extract_embeddings(index_training, index_training.ntotal))
random_paper_embeddings = normalize(extract_embeddings(index_random, index_random.ntotal))

labels = np.array([1 if i < 5 else 0 for i in range(index_training.ntotal)])

classifier = LogisticRegression(max_iter=1000)
classifier.fit(training_embeddings, labels)

def get_similarity(random_embedding, training_embeddings):
    similarity_scores = np.dot(training_embeddings, random_embedding)
    return similarity_scores

def predict_publishability(embedding):
    return "1" if classifier.predict([embedding])[0] == 1 else "0"

CONFERENCES = ["CVPR", "NeurIPS", "EMNLP", "TMLR", "KDD"]

def predict_conference(rationale):
    input_text = f"Choose suitable conference: {rationale}"
    input_ids = tokenizer.encode(input_text, return_tensors="pt")
    output_ids = t5_model.generate(input_ids, max_length=50, num_beams=5, early_stopping=True)
    predicted_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    if "computer vision" in predicted_text.lower():
        return "CVPR", "This paper focuses on innovations in computer vision."
    elif "neural networks" in predicted_text.lower() or "machine learning" in predicted_text.lower():
        return "NeurIPS", "This work aligns with state-of-the-art research in machine learning."
    elif "natural language" in predicted_text.lower():
        return "EMNLP", "The study advances natural language processing methodologies."
    elif "review" in predicted_text.lower():
        return "TMLR", "This paper is well-suited for a theoretical review publication."
    elif "data mining" in predicted_text.lower() or "knowledge discovery" in predicted_text.lower():
        return "KDD", "The research addresses key challenges in data mining and knowledge discovery."
    else:
        return "na", "The paper does not match any specific conference criteria."

class PaperInput(pw.Schema):
    paper_id: str
    embedding: np.ndarray

class PaperOutput(pw.Schema):
    paper_id: str
    publishable: str
    conference: str
    rationale: str

def classify_paper(paper_id, embedding):
    similarity_scores = get_similarity(embedding, training_embeddings)
    max_similarity_score = np.max(similarity_scores)
    threshold = 0.3

    if max_similarity_score >= threshold:
        publishable = predict_publishability(embedding)
        if publishable == "1":
            rationale = "The paper is relevant and has significant alignment with conference topics."
            conference, detailed_rationale = predict_conference(rationale)
        else:
            rationale = "The paper does not align well with publishable standards."
            conference = "na"
            detailed_rationale = "Not suitable for any major conference."
    else:
        publishable = "0"
        rationale = "The paper has low similarity with the training dataset."
        conference = "na"
        detailed_rationale = "Insufficient relevance to suggest a conference."

    return paper_id, publishable, conference, detailed_rationale

papers_stream = pw.io.python.iterable(
    [
        {"paper_id": f"P{i+1:03d}", "embedding": random_paper_embeddings[i]}
        for i in range(len(random_paper_embeddings))
    ],
    schema=PaperInput
)

results = papers_stream.select(
    paper_id=papers_stream.paper_id,
    publishable=pw.apply(lambda emb, pid: classify_paper(pid, emb)[1], papers_stream.embedding, papers_stream.paper_id),
    conference=pw.apply(lambda emb, pid: classify_paper(pid, emb)[2], papers_stream.embedding, papers_stream.paper_id),
    rationale=pw.apply(lambda emb, pid: classify_paper(pid, emb)[3], papers_stream.embedding, papers_stream.paper_id),
)

pw.io.csv.write(results, "results_pathway.csv")

pw.run()
