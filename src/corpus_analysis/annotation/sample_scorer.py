"""Score sampled reviews 0-10 for favourability with GPT-4 and write the score as a header (was: sample_analyser.py).

Status: alternative approach. The 300 scores used for evaluation were assigned by human annotators, not by this script.
Rewrites the files in data/processed/sampled_regression_texts/ in place. Needs OPENAI_API_KEY.
Run: python sample_analyser.py
"""
import os
import time
import re
from openai import OpenAI

# Initialize OpenAI client; the key is read from the environment (see .env.example)
from corpus_analysis.utils.env import get_openai_api_key
from corpus_analysis import paths
OPENAI_API_KEY = get_openai_api_key()  # read from the environment / .env; never stored in code
client = OpenAI(api_key=OPENAI_API_KEY)

# Prompt template for evaluating review favourability
template = """
You are an expert music critic analyzing Resident Advisor electronic music reviews. Given the full text of a review, your task is to assign a single numeric score from 0 to 10 representing how favourably the review portrays the subject artist and release.

- 0: extremely negative or critical
- 5: neutral or mixed commentary
- 10: extremely positive or glowing praise

Be a rigorous assessor:
- Only assign 9 or 10 to the most exceptional, rare, unequivocally glowing reviews.
- Typical positive reviews should score around 6–7.
- Subtler praise or qualified positivity might earn a 4–5.

Critically evaluate the review before responding. Provide only the numeric score (for example, "7"), without explanation or any additional text.

Review text:
{text}

Score:
"""

#first 166 reviewed (sorting by smallest file size first)

def get_score(review_text: str) -> float:
    prompt = template.format(text=review_text)
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": "You are a knowledgeable music critic."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.0
    )
    answer = response.choices[0].message.content.strip()
    match = re.search(r"\d+(?:\.\d+)?", answer)
    if match:
        return float(match.group())
    raise ValueError(f"Could not parse a score from answer: {answer!r}")









def process_reviews(folder: str):
    for fname in os.listdir(folder):
        if not fname.lower().endswith('.txt'):
            continue
        path = os.path.join(folder, fname)
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read().strip()

        try:
            score = get_score(content)
        except Exception as err:
            print(f"Error scoring {fname}: {err}")
            continue

        header = f"Score: {score}\n\n---\n\n"
        with open(path, 'w', encoding='utf-8') as f:
            f.write(header + content)

        print(f"Processed {fname}: Score {score}")
        time.sleep(1)

if __name__ == "__main__":
    process_reviews(paths.SAMPLED_TEXTS_DIR)
