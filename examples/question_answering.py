"""Answer questions from a collection of papers, with BERT.

    pip install transformers sentence-transformers pandas
    python examples/question_answering.py papers.zip "How long are individuals contagious?"

papers.zip holds one JSON file per paper in the format of the CORD-19 dataset (paper_id, metadata.title, abstract,
body_text). The papers are cut into passages of about 90 tokens. For a question, the papers with the most similar
passage are selected (sentence embeddings), and BERT, trained on SQuAD, marks the answer in every one of them.
"""
import argparse
import json
import re
import zipfile

import numpy as np
import torch

READER = "bert-large-uncased-whole-word-masking-finetuned-squad"
ENCODER = "distilbert-base-nli-stsb-mean-tokens"
STOPS = {"!", ".", "?", ";"}

CLEANING = [(re.compile(pattern), replacement) for pattern, replacement in [
    (r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", "MAIL"),
    (r"https\:\/\/doi\.org[^\s]+", "DOI"),
    (r"(\()?\s?http(s)?\:\/\/[^\)]+(\))?", r"\g<1>LINK\g<3>"),
    (r"(\w\s+){3,}", " "),                                    # letters with spaces in between: s u m m a r y
    (r"(\[\d+\]\,?\s?){3,}(\.|\,)?", r" \g<2>"),              # [3] [4] [5]
    (r"\[[\d\,\s]+\]", " "),                                  # [3, 4, 5]
    (r"(\(\d+\)\s){3,}", " "),                                # (1) (2) (3)
    (r"(\d+)\.(\d+)", r"\g<1>,\g<2>"),                        # 1.3 is not the end of a sentence
    (r"\.(\s)?([^A-Z\s])", r" \g<1>\g<2>"),                   # abbreviations: i.e.
    (r" {2,}", " "),
    (r"\.{2,}", "."),
]]


def clean(text):
    for pattern, replacement in CLEANING:
        text = pattern.sub(replacement, text)
    return text.lower()


def split_tokens(tokens, length=90):
    """Cut a list of tokens into passages that end with a sentence, each as close to `length` as possible."""
    passages = []
    while tokens:
        stops = [i + 1 for i, token in enumerate(tokens) if token in STOPS]
        if len(tokens) < length or not stops:
            return passages + [tokens]
        before = max((i for i in stops if i <= length), default=None)
        after = min((i for i in stops if i > length), default=None)
        if after is None or (before is not None and length - before < after - length - 1):
            end = before
        else:
            end = after
        passages.append(tokens[:end])
        tokens = tokens[end:]
    return passages


def read_papers(path):
    """Titles and texts of all papers in a zip file, without duplicates."""
    papers = {}
    with zipfile.ZipFile(path) as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith(".json")):
            content = json.loads(archive.read(name))
            text = ". ".join(part["text"] for part in content["body_text"])
            if text:
                papers.setdefault(content.get("metadata", {}).get("title") or name, text)
    return list(papers), list(papers.values())


class QuestionAnswering:
    def __init__(self, papers, reader=READER, encoder=ENCODER, device=None):
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(reader)
        self.reader = AutoModelForQuestionAnswering.from_pretrained(reader).to(self.device).eval()
        self.encoder = SentenceTransformer(encoder, device=self.device)
        self.titles, texts = read_papers(papers)
        self.passages = [self._passages(text) for text in texts]
        self.embeddings = [self._embed(passages) for passages in self.passages]

    def _passages(self, text):
        tokens = self.tokenizer.tokenize(clean(text))
        return [self.tokenizer.convert_tokens_to_string(p) for p in split_tokens(tokens)]

    def _embed(self, texts):
        return self.encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def ask(self, question, papers=5):
        """The answers of the most similar papers: list of (title, answer, score)."""
        query = self._embed([question.replace("?", "")])[0]
        similarity = np.array([(embeddings @ query).max() for embeddings in self.embeddings])
        return [(self.titles[i], *self._read(question, self.passages[i])) for i in similarity.argsort()[::-1][:papers]]

    @torch.no_grad()
    def _read(self, question, passages):
        """The best answer in the passages of one paper and its score."""
        answers = []
        for passage in passages:
            inputs = self.tokenizer(question, passage, return_tensors="pt", truncation="only_second", max_length=510)
            output = self.reader(**inputs.to(self.device))
            ids = inputs["input_ids"][0]
            first = ids.tolist().index(self.tokenizer.sep_token_id) + 1        # the passage follows the question
            start = first + int(output.start_logits[0, first:].argmax())
            end = start + int(output.end_logits[0, start:].argmax())
            text = self.tokenizer.decode(ids[start:end + 1], skip_special_tokens=True).strip(" .,")
            answers.append((text, float(output.start_logits[0, start] + output.end_logits[0, end])))
        return max(answers, key=lambda answer: answer[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("papers", help="zip file with the papers")
    parser.add_argument("question", nargs="+")
    parser.add_argument("--top", type=int, default=5, help="number of papers to read")
    args = parser.parse_args()
    model = QuestionAnswering(args.papers)
    for question in args.question:
        print(question)
        for title, answer, score in model.ask(question, args.top):
            print(f"  {score:6.2f}  {answer}   [{title}]")


if __name__ == "__main__":
    main()
