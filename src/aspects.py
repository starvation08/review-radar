import re

ASPECTS = {
    "battery": ["battery"],
    "charging": ["charge", "charges", "charging", "charger"],
    "build quality": ["broke", "broken", "crack", "cracked", "flimsy", "sturdy"],
    "fit": ["fit", "fits", "loose", "tight"],
    "price": ["price", "expensive", "cheap", "money"],
    "delivery": ["delivery", "shipping", "arrived", "package"]}

def tag(review):
    out = []
    # split into sentences, and also at "but"
    for s in re.split(r"(?<=[.!?])\s+|\bbut\b", str(review), flags=re.I):
        words = set(re.findall(r"[a-z]+", s.lower()))
        out += [(a, s.strip()) for a, keys in ASPECTS.items() if words & set(keys)]
    return out