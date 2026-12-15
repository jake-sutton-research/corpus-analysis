"""Classify subject nouns into four evaluative-weight classes with GPT-4o (was: subject_noun_classifier.py).

Writes data/lexicon/subject_nouns.json (strong 2.0, medium 1.5, weak 1.2, weakest 1.0). Needs OPENAI_API_KEY.
Run: python subject_noun_classifier.py
"""
# classify_subject_nouns.py
# Script to categorize each subject noun by evaluative importance using separate API calls with example sentences

from openai import OpenAI
import json


def main():
    # API key is read from the environment (see .env.example)
    from corpus_analysis.utils.env import get_openai_api_key
    from corpus_analysis import paths
    OPENAI_API_KEY = get_openai_api_key()  # read from the environment / .env; never stored in code
    client = OpenAI(api_key=OPENAI_API_KEY)

    # Load extracted subject nouns and their example sentences
    with open(paths.CORPUS_MINING_JSON, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Prepare the output structure
    classification = {
        "strong": {},
        "medium": {},
        "weak": {},
        "weakest": {}
    }

    # System prompt for each API call
    system_prompt = """You are a specialist in analyzing sentiment within Resident Advisor electronic-music reviews (2002–2024). Your goal is to determine how much emphasis to assign to sentences containing a specific subject noun, gauging whether they offer an evaluation of the main subject (artist, release, track, etc.) rather than simply describing style, mood, influences, or context.

For the noun identified by the user, consider both the example sentences provided and your broader understanding of how evaluative versus descriptive uses of that noun typically appear in the corpus. Then assign one of four weight categories based on the likelihood that sentences mentioning this noun are truly evaluative:
• Strong (2.0): More than 80% are evaluative - album, track, song, single, release, ep, lp
• Medium (1.5): 60–80% are evaluative - remix, performance, producer, artist, dj
• Weak (1.2): 40-60% are evaluative - mix, beat, vocals, melody, hook, riff, drum, synth, bassline, ambience, set, crowd
• Weakest (1.0): Fewer than 40% are evaluative - genre, structure, harmony, arrangement, texture, reverb, echo, tempo, loop

Assigning a subject noun to the ‘Weakest’ category indicates that sentences using it should receive no additional upweighting.

Respond with exactly the following JSON and nothing else:
{\"category\":\"<strong|medium|weak|weakest>\",\"weight\":<2.0|1.5|1.2|1.0>}"""

    # Iterate through each noun entry
    for entry in data['subject_nouns']:
        noun = entry[0]
        examples_dict = entry[3] or {}
        # Flatten example sentences
        sentences = []
        for demo_sentences in examples_dict.values():
            sentences.extend(demo_sentences)

        # Build the user prompt including noun and its examples
        example_text = "\n".join(f"- {s}" for s in sentences)
        user_prompt = f"""Subject noun: '{noun}'
Example sentences:
{example_text}

Now classify this subject noun into one of four categories (strong, medium, weak, weakest) based on the likelihood its sentences are truly evaluative. Respond with exactly:
{{"category":"<strong|medium|weak|weakest>","weight":<2.0|1.5|1.2|1.0>}}"""

        # API call for this noun
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.5,
        )

        # Parse the JSON response
        content = response.choices[0].message.content.strip()
        try:
            result = json.loads(content)
            category = result['category']
            weight = result['weight']
            classification[category][noun] = weight
            print(f"Evaluated '{noun}': category = {category}, weight = {weight}")
        except Exception as e:
            print(f"Error parsing response for '{noun}': {e}\nResponse content: {content}")

    # Save the final classification output
    with open(paths.SUBJECT_NOUNS_JSON, 'w', encoding='utf-8') as f:
        json.dump(classification, f, indent=2, ensure_ascii=False)

    print("Completed classification for all subject nouns.")


if __name__ == "__main__":
    main()
