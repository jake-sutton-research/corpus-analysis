"""Stand-in for the `openai` package used ONLY by the preservation tests.

No network access. Every request (model, temperature, messages) is appended to the file named by
FAKE_OPENAI_LOG so that the requests made by the original and the reorganised code can be compared.
Replies are deterministic functions of the request text.
"""
import hashlib, json, os

class OpenAIError(Exception):
    pass

def _h(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)

def _reply(messages):
    system = messages[0]["content"] if messages else ""
    user = messages[-1]["content"]
    h = _h(user)
    if "Author Gender" in user:  # gender labeller
        ag = ["Cisgender Man", "FLINTA", "Unknown", "Organisation"][h % 4]
        rg = ["Cisgender Man", "FLINTA", "Male Group", "Mixed Group", "FLINTA Group"][(h >> 3) % 5]
        if h % 7 == 0:
            return "I could not decide."  # exercises the 'Unknown' fallbacks
        return f"Reasoning: pronouns and context.\n[Author Gender: {ag}\nArtist Name: Artist {h % 97}\nArtist Gender: {rg}]"
    if "refining VADER" in system:  # lexicon builder
        if h % 5 == 0 and not os.environ.get("_FAKE_RETRIED_" + str(h % 100000)):
            os.environ["_FAKE_RETRIED_" + str(h % 100000)] = "1"
            return "not json"  # exercises one retry
        mod = [None, None, None, "intensifier", "attenuator", "negator"][(h >> 5) % 6]
        score = None if (h >> 9) % 6 == 0 else (0.0 if mod else round(((h >> 11) % 81) / 10 - 4, 1))
        return json.dumps({"new_score": score, "action": ["UPDATE", "KEEP"][(h >> 2) % 2 if not mod else 0], "rationale": f"fixture rationale {h % 1000}",
                           "confidence": round(((h >> 7) % 11) / 10, 1), "ambivalent": bool((h >> 13) % 2), "modifier_effect": mod})
    if "Subject noun:" in user:  # subject-noun classifier
        if h % 6 == 0:
            return "no json here"  # exercises the parse-error path
        cat, w = [("strong", 2.0), ("medium", 1.5), ("weak", 1.2), ("weakest", 1.0)][h % 4]
        return json.dumps({"category": cat, "weight": w})
    if "Score:" in user:  # sample scorer
        return "no number" if h % 5 == 0 else str([3, 5, 6.5, 7, 8][h % 5])
    return "unrecognised request"

class _Message:
    def __init__(self, content): self.content = content
class _Choice:
    def __init__(self, content): self.message = _Message(content)
class _Response:
    def __init__(self, content): self.choices = [_Choice(content)]

class _Completions:
    def create(self, model=None, messages=None, temperature=None, **kwargs):
        log = os.environ.get("FAKE_OPENAI_LOG")
        if log:
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"model": model, "temperature": temperature, "messages": messages, "extra": sorted(kwargs)}, ensure_ascii=False, sort_keys=True) + "\n")
        return _Response(_reply(messages))

class _Chat:
    def __init__(self): self.completions = _Completions()

class OpenAI:
    def __init__(self, api_key=None, **kwargs):
        self.api_key = api_key
        self.chat = _Chat()
