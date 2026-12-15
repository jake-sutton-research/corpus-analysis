"""Label each review with author gender, artist name and artist gender using GPT-4o (was: review_labeller.py).

Results are cached in data/cache/label_cache.json after every review; labelled copies of the reviews are written
to data/processed/gendered_reviews/. Needs OPENAI_API_KEY (see .env.example).
Run: python review_labeller.py
"""
import os
import re
import json
from time import sleep
from openai import OpenAI
from corpus_analysis import paths

# --- Configuration ---
REVIEW_FOLDER = paths.REVIEWS_DIR
CACHE_FILE = paths.LABEL_CACHE_JSON
GENDERED_REVIEW_FOLDER = paths.GENDERED_REVIEWS_DIR_LABELLER
from corpus_analysis.utils.env import get_openai_api_key
API_KEY = get_openai_api_key()  # read from the environment / .env; never stored in code
MODEL_NAME = "gpt-4o"

# --- Initialize OpenAI client ---
client = OpenAI(api_key=API_KEY)

# --- Load gender cache ---
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, "r") as f:
        gender_cache = json.load(f)
else:
    gender_cache = {}

# --- Utility: Extract metadata and content from review file ---
def extract_full_review(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    title_match = re.search(r"^Title:\s*(.+)$", content, re.MULTILINE)
    author_match = re.search(r"^Author:\s*(.+)$", content, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else "Missing Title"
    author = author_match.group(1).strip() if author_match else "Missing Author"
    return title, author, content

# --- Query ChatGPT to infer author and artist genders ---
def infer_genders(full_text, cache_key):
    if cache_key in gender_cache:
        return gender_cache[cache_key]

    prompt = f"""You are a researcher analysing the gender identity of music producers and review authors in the context of electronic music journalism.

Your task is to determine the most likely gender identity of both the **artist** and the **author** of the review. You must also identify the **primary artist/group name** being reviewed.

Base your judgment on the following information sources, listed in order of importance:
1. **Pronouns or direct references** in the review (e.g. "he", "she", "they", "trans artist", "all-female", etc.)
2. **Public knowledge** about the person or group
3. **Name-based inference**, from real names of individuals only (e.g. in an album featuring tracks by “Keith Miles” and “Steve Branson”, both artists are most likely cisgender men, making them a male group)

Before responding, carefully and critically evaluate all available information in the review. Follow the priorities and additional guidance provided.

### Accepted values for artist gender:
- Cisgender Man
- FLINTA (includes women, lesbians, intersex, non-binary, trans, and agender people)
- Organisation (authors only)
- Male Group (artists only)
- FLINTA Group (artists only)
- Mixed Group (artists only)
- Unknown
- Unknown Group

Additional guidance:
- IMPORTANT: If multiple artists are mentioned, identify only the artist(s) who are the main subject of the release being reviewed. Do not include artists referenced for comparison, influence, remixing, etc., unless they are co-creators of the reviewed work.
- The main artist(s) are usually best identified using the review’s title line, as it often reflects the credited release; however, treat this as a strong clue rather than an absolute rule. If the review body clearly focuses on a different subject or provides clearer evidence of the artist’s identity, prioritise the review content.
- If the artist name in the title appears to be incorrect, ambiguous, or inconsistent with the review body, use the name that is most clearly associated with the actual creator of the release based on the content.
- If the reviewed release is a collaboration, use the full listed names from the title (e.g. "DJ Stingray & Helena Hauff"). If it is a named group or collective (e.g. "Daft Punk", "The Knife", "Discwoman"), use the group name.
- When the reviewed artist is a collaboration or group, determine the group gender category based on the identifiable members (discounting any whose gender is indeterminable). If most identifiable members are clearly cis men or clearly FLINTA, classify the group as Male Group or FLINTA Group respectively. Use Mixed Group only when the gender composition is balanced or uncertain, and use Unknown Group only when the group’s gender composition is truly indeterminate. In cases where most evidence supports one gender—even if a subset of information is ambiguous—lean toward classifying the group as that gender.
- If the first name of an individual (artist or author) is clearly gendered (e.g. Dave, Claire, Michael, Anna), you may reliably infer their gender in the absence of conflicting information. Use “Unknown” only when a name is truly ambiguous (e.g. Jamie, Taylor, Alex) or when the cues are insufficient or contradictory. If a name is widely recognized as clearly feminine or masculine and there are no conflicting signals, confidently infer that gender.
- Use “Unknown” when an individual’s gender cannot be reasonably inferred from their name, pronouns, context, or public knowledge.
- Use “Unknown Group” only when the group’s gender composition is genuinely unclear or there is insufficient information about its members. If the available information strongly suggests the group is composed mostly or entirely of cis men or FLINTA individuals, classify the group accordingly as Male Group or FLINTA Group.

### Output format:
Respond **only** and **exactly** in the following format — no explanation, no additional commentary, and no extra text:
[Author Gender: X
Artist Name: Y
Artist Gender: Z]

### Example:
If the review says “Harry aka Lemon 8” released on Bedrock Records and uses "he", and the author is “Resident Advisor,” then your output should be:
[Author Gender: Organisation
Artist Name: Lemon 8
Artist Gender: Cisgender Man]

Now analyse the following review.

First, reason through the review. Identify pronouns, artist mentions, label associations, and any other contextual evidence. If the subject is a group or collaboration, determine the appropriate group gender category based on the identifiable members using majority signals when possible. (Remember: the review’s title is a strong signal for the artist name but should be overridden if the review body provides clearer identification.)

Then, on a new line, return your final answer in this **exact format**, and nothing else:
[Author Gender: X
Artist Name: Y
Artist Gender: Z]

{full_text}
"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a helpful, unbiased analyst."},
                {"role": "user", "content": prompt.strip()}
            ],
            temperature=0.4,
        )
        output = response.choices[0].message.content.strip()
        output = re.sub(r"^\[|\]$", "", output)

        # Extract gender and artist info using regex
        author_gender = re.search(r"Author Gender:\s*(.+)", output)
        artist_name = re.search(r"Artist Name:\s*(.+)", output)
        artist_gender = re.search(r"Artist Gender:\s*(.+)", output)

        author_gender = author_gender.group(1).strip() if author_gender else "Unknown"
        artist_name = artist_name.group(1).strip() if artist_name else "Unknown"
        artist_gender = artist_gender.group(1).strip() if artist_gender else "Unknown"

        gender_cache[cache_key] = (author_gender, artist_name, artist_gender)
        return author_gender, artist_name, artist_gender

    except Exception as e:
        print(f"❌ Error for {cache_key}: {e}")
        return "error", "error", "error"

# --- Insert gender labels into the original review and save ---
def save_gendered_review(full_text, author_gender, artist_name, artist_gender, original_filename):
    lines = full_text.splitlines()
    new_lines = []
    inserted = False

    for line in lines:
        new_lines.append(line)
        if not inserted and line.startswith("Author:"):
            new_lines.extend([
                f"Author Gender: {author_gender}",
                f"Artist Name: {artist_name}",
                f"Artist Gender: {artist_gender}"
            ])
            inserted = True

    os.makedirs(GENDERED_REVIEW_FOLDER, exist_ok=True)
    output_path = os.path.join(GENDERED_REVIEW_FOLDER, original_filename)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(new_lines))

# --- Main loop over reviews ---
def main():
    files = [f for f in os.listdir(REVIEW_FOLDER) if f.endswith(".txt")]
    results = []
    skipped = 0

    for file in files:
        filepath = os.path.join(REVIEW_FOLDER, file)
        title, author, full_text = extract_full_review(filepath)
        cache_key = f"{file}::{title}::{author}"

        if cache_key in gender_cache:
            skipped += 1
            continue

        if skipped > 0:
            print(f"⚠️ Skipped {skipped} previously processed file(s).")
            skipped = 0

        if "Missing" in title or "Missing" in author:
            print(f"⚠️ Skipping {file} — missing metadata.")
            gender_cache[cache_key] = ("Unknown", "Unknown", "Unknown")
            continue

        author_gender, artist_name, artist_gender = infer_genders(full_text, cache_key)
        print(f"✅ {file} — Artist: {artist_gender} | Author: {author_gender}")

        save_gendered_review(full_text, author_gender, artist_name, artist_gender, file)
        
        results.append({
            "file": file,
            "title": title,
            "author": author,
            "author_gender": author_gender,
            "artist_name": artist_name,
            "artist_gender": artist_gender
        })

        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(gender_cache, f, indent=2)

if __name__ == "__main__":
    main()
