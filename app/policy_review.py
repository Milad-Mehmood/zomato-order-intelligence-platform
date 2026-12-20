"""Independent lexical evidence for a human reviewing a proposed policy."""

import re
from collections import Counter
from math import log
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# Expressions apply symmetrically to incoming questions and indexed documents.
CONCEPTS = {
    "missing": r"missing|(?:never|not|didn't) (?:received?|arrive[ds]?|delivered)|left out",
    "reimbursement": r"refund\w*|compensat\w*|money back|reimburs\w*",
    "preparation": r"prepar\w*|cook\w*|kitchen",
    "courier": r"rider|courier|delivery (?:partner|driver|person)",
    "unreachable": r"unreachable|cannot be reached|no answer|not (?:answering|picking up)|won't answer",
    "complaint": r"complain\w*|spoilt|spoiled|stale|rotten",
    "allergy": r"allerg\w*",
    "deletion": r"eras\w*|delet\w*",
    "discount_code": r"(?:coupon|promo|voucher) codes?",
    "payout": r"payouts?|paid out",
    "phone": r"mobile|phone",
    "delay": r"delay\w*|late[r]?|overdue",
    "cancellation": r"cancel\w*",
}
GENERIC = ENGLISH_STOP_WORDS.union({"order", "orders", "delivery", "food", "please"})


def evidence(text):
    text = text.lower()
    features = {token for token in re.findall(r"[a-z]{4,}", text) if token not in GENERIC}
    features.update(re.findall(r"\b[a-z]+(?:-[a-z]+)*-\d+\b", text))
    for name, pattern in CONCEPTS.items():
        if re.search(r"\b(?:" + pattern + r")\b", text):
            features.add("intent_" + name)
    return features


class PolicyReview:
    def __init__(self, corpus):
        self.index = {d["doc_id"]: evidence(d["doc_id"] + " " + d["text"]) for d in corpus}
        counts = Counter(t for features in self.index.values() for t in features)
        self.weight = {t: log(len(corpus) / n) for t, n in counts.items()}

    def assess(self, question, proposed=None):
        terms = evidence(question)
        scores = {}
        for doc, features in self.index.items():
            overlap = sorted(terms & features)
            scores[doc] = sum(self.weight[t] for t in overlap)
        best = max(scores, key=scores.get)
        if not scores[best] or list(scores.values()).count(scores[best]) > 1:
            return "review", None, "No unique lexical match"
        shared = sorted(terms & self.index[best])
        if proposed != best:
            return "review", best, "Source unconfirmed"
        if len(shared) < 2 and best.lower() not in terms:
            return "review", best, "Only one shared signal"
        return "retain", best, "Lexical agreement"
