# baseline
import heapq
import evaluate
import re

def baseline(tfidf):
    topK = 2
    answers = []

    for entry in dataset['test']:
        raw_text = entry['dialogue'].replace("\n", " ").replace("\r", "")
        dialogue = [s.strip() for s in re.split(r'[.?!]', raw_text) if s.strip()]

        try:
            pred_tfidf = tfidf.fit_transform(dialogue)
        except:
            answers.append("")
            continue

        means = pred_tfidf.mean(axis=1)
        scores = []
        for i, sentence in enumerate(dialogue):
            sentence_score = means[i,0]
            scores.append((i, sentence_score, sentence.rstrip("\r")))

        best_sentences = heapq.nlargest(topK, scores, key=lambda x: x[1])

        best_sentences.sort(key=lambda x: x[0])
        answers.append(". ".join(item[2] for item in best_sentences) + '.')

    return answers

model = TfidfVectorizer()
preds = baseline(tfidf=model)
refs = dataset["test"][:]['summary']
print(preds[0])
print(refs[0])
rouge = evaluate.load("rouge")
results = rouge.compute(predictions=preds, references=refs)
print(results)