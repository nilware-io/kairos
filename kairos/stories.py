# SPDX-License-Identifier: MIT
"""The five fixed test stories, verbatim from «Καιρός Ο5γ.md», lines 325-341.

They never enter training. PAUSE marks a two-second silence for the reader
(line 321). Stage 0 feeds untimed text, so the marker is removed from the
model input and the word that follows it is flagged `after_pause`.
"""

PAUSE = "[παύση]"

STORIES = [
    ("red_ball", "The Red Ball",
     "Tom has a red ball. Bounce, bounce, bounce! The ball goes to the cat. "
     "Bounce, bounce, bounce! The ball goes to the dog. Bounce, bounce, bounce! "
     "The ball goes to Mum. Mum catches the ball. Tom laughs. "
     "The cat and the dog are happy too."),
    ("door", "Who Is at the Door?",
     "Knock, knock. Who is at the door? Is it the duck? No, it is not the duck. "
     "Knock, knock. Is it the goat? No, it is not the goat. Knock, knock. "
     "[παύση] It is Grandma! She has a big cake."),
    ("quiet_owl", "The Quiet Owl",
     "Owl likes the night. The sun goes down. [παύση] The stars come out. "
     "[παύση] Everyone is asleep. Owl opens her big eyes. Hoo, hoo. "
     "In the morning Owl closes her eyes, and everyone wakes up."),
    ("sam_shares", "Sam Shares",
     "Sam has two apples. Lily has no apples. Lily is sad. "
     "Sam gives Lily one apple. Now Sam has one apple, and Lily has one apple. "
     "They eat their apples together. Crunch, crunch."),
    ("rain_song", "The Rain Song",
     "Drip, drop. Drip, drop. The rain is falling. Drip, drop. Drip, drop. "
     "The frog sings with the rain. Drip, drop, croak! Drip, drop, croak! "
     "Then the sun comes out, [παύση] and the rain stops. The frog stops too."),
]


def split_words(body):
    """Return (clean_text, spans, after_pause).

    A word is a whitespace-delimited chunk, punctuation attached ("ball.").
    clean_text joins the words with single spaces; spans[i] is the (start, end)
    character range of word i in clean_text.
    """
    words, flags, pending = [], [], False
    for chunk in body.split():
        if chunk == PAUSE:
            pending = True
            continue
        words.append(chunk)
        flags.append(pending)
        pending = False
    spans, pos = [], 0
    for w in words:
        spans.append((pos, pos + len(w)))
        pos += len(w) + 1
    return " ".join(words), spans, flags


def units_to_words(offsets, spans):
    """Map each unit (token) to the word that contains its last character."""
    out, w = [], 0
    for start, end in offsets:
        last = end - 1
        while last >= spans[w][1]:
            w += 1
        if last < spans[w][0]:
            raise ValueError(f"unit {start, end} falls between words")
        out.append(w)
    return out
