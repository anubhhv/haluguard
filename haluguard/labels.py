import re, string


def norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def is_correct(pred, aliases):
    p = norm(pred)
    return int(any(norm(a) and (norm(a) == p or norm(a) in p) for a in aliases))
