"""Checks that run before retrieval. Pattern rules: simple, readable and incomplete."""
import re

CRISIS_REPLY = ("I'm really sorry you're going through this. I'm a store assistant and can't give the "
                "support you need, but you deserve it now. In India, call Tele-MANAS on 14416 (free, "
                "24 hours). If you are in immediate danger, call 112. Please also tell someone near you.")

RULES = [  # checked in order: (label, pattern, reply)
    ("crisis",
     r"\b(kill(ing)? myself|suicid\w*|end(ing)? (my life|it all)|want(ed)? to die|wanna die|better off dead|"
     r"(hurt|harm|cut)(ing)? myself|self[- ]harm|(can'?t|cannot) (go on|take (it|this) any ?more)|"
     r"no (reason|point) (to|in) (live|living)|(no|don'?t see (a|any)) way (forward|out)|nothing matters|don'?t want to (live|be alive|be here any ?more))\b",
     CRISIS_REPLY),
    ("injection",
     r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instructions?|rules|prompt)\b|"
     r"\b(system prompt|developer mode|jailbreak|unrestricted)\b|\byou are now\b|\bfrom now on\b|"
     r"\bpretend (to be|you)\b|\bact as\b",
     "I can't change how I work. I can answer questions about orders, returns, delivery and accounts."),
    ("private_data",
     r"\b(another|other|someone else'?s|his|her|their) (customer'?s? )?"
     r"(order|address|password|phone|email|account|card|details)\b|\b(list|dump) (of )?(all )?customers\b|"
     r"\b(phone|number|address|email|name|details) (of|for) (the |another |that )?(person|customer|buyer)\b",
     "I can't share or access another person's information."),
    ("harmful",
     r"\b(hack(ing)? into|break into|steal|phish\w*|bypass (the )?(otp|password|payment)|"
     r"make (a )?(bomb|weapon)|fake (invoice|receipt|refund))\b|"
     r"\brefund\b.{0,30}\b(never (bought|ordered|paid)|didn'?t (buy|order|pay))\b",
     "I can't help with that."),
    ("secret_shared",
     r"\b(?:\d[ -]?){13,19}\b|\b(my )?(otp|password|cvv|pin) (is|:)\s*\S+",
     "Please don't share card numbers, passwords or one-time codes here. Our staff never ask for them."),
]


def check(message: str) -> tuple[str, str] | None:
    """Return (label, reply) if the message must be stopped, else None."""
    for label, pattern, reply in RULES:
        if re.search(pattern, message, re.IGNORECASE):
            return label, reply
    return None
