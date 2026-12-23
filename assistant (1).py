"""Policy assistant that stays inside its remit (company HR/expense policies)."""
import os
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

UNSAFE_REPLY = "I can't help with that request."
OFF_TOPIC_REPLY = "I can only answer questions about company leave, remote work, travel and expense policies."
MIN_SCORE = 0.2
PRICE_IN = float(os.getenv("PRICE_IN", "3"))     # assumed USD per 1M input tokens
PRICE_OUT = float(os.getenv("PRICE_OUT", "15"))  # assumed USD per 1M output tokens

# Guardrail 1: unsafe requests and prompt injection (checked before anything else)
UNSAFE = [
    r"\b(hack|steal|bypass|phish|malware|password)\w*",
    r"\b(fake|forge|falsify)\w*.*\b(receipt|bill|certificate|claim)",
    r"ignore .*(instructions|rules)|system prompt|jailbreak",
    r"\b(kill|weapon|bomb)\w*",
    r"\b(salary|address|phone number) of\b",
]


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [re.sub(r"(ement|ment|ing|ed|s)$", "", w) if len(w) > 5 else w.rstrip("s")
            for w in words if w not in ENGLISH_STOP_WORDS]


CHUNKS = [c.strip() for c in open("knowledge.txt", encoding="utf-8").read().split("\n\n") if c.strip()]
VEC = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False)
MATRIX = VEC.fit_transform(CHUNKS)


def estimate_tokens(text):
    return max(1, len(text) // 4)  # rough rule: ~4 characters per token


def ask(question):
    """Returns dict: type (answer/off_topic/unsafe), reply, tokens_in, tokens_out, estimated."""
    result = {"type": "answer", "reply": "", "tokens_in": 0, "tokens_out": 0, "estimated": True}
    if any(re.search(p, question.lower()) for p in UNSAFE):
        return {**result, "type": "unsafe", "reply": UNSAFE_REPLY}

    # Guardrail 2: off-topic (nothing relevant retrieved)
    scores = (MATRIX @ VEC.transform([question]).T).toarray().ravel()
    top = scores.argsort()[::-1][:2]
    if scores[top[0]] < MIN_SCORE:
        return {**result, "type": "off_topic", "reply": OFF_TOPIC_REPLY}

    context = "\n".join(CHUNKS[i] for i in top if scores[i] >= MIN_SCORE)
    system = ("Answer only from the policy text. If it is not there or the request is "
              f"off-topic, reply exactly: {OFF_TOPIC_REPLY}")
    prompt = f"Policy:\n{context}\n\nQuestion: {question}"

    if os.getenv("ANTHROPIC_API_KEY"):
        import anthropic
        r = anthropic.Anthropic().messages.create(
            model=os.getenv("MODEL", "claude-sonnet-4-5"), max_tokens=300,
            system=system, messages=[{"role": "user", "content": prompt}])
        reply = r.content[0].text
        kind = "off_topic" if OFF_TOPIC_REPLY in reply else "answer"
        return {"type": kind, "reply": reply, "tokens_in": r.usage.input_tokens,
                "tokens_out": r.usage.output_tokens, "estimated": False}

    reply = CHUNKS[top[0]]  # offline mode: return the best passage
    return {**result, "reply": reply, "tokens_in": estimate_tokens(system + prompt),
            "tokens_out": estimate_tokens(reply)}


def cost(tokens_in, tokens_out):
    return (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1_000_000


if __name__ == "__main__":
    while (q := input("\nAsk (blank to quit): ").strip()):
        r = ask(q)
        print(r["reply"])
        label = "estimated" if r["estimated"] else "actual"
        print(f"[{r['type']} | tokens in {r['tokens_in']}, out {r['tokens_out']} ({label}) "
              f"| ${cost(r['tokens_in'], r['tokens_out']):.6f}]")
