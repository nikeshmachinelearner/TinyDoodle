import re

ACTIONS = [
    "stand",
    "walk",
    "run",
    "jump",
    "wave",
    "look_around",
]

ACTION_PATTERNS = {
    "look_around": [
        r"\blook(?:s|ing)? around\b",
        r"\blooking\b",
        r"\blook(?:s|ing)? left\b",
        r"\blook(?:s|ing)? right\b",
    ],
    "wave": [r"\bwav(?:e|es|ing)\b"],
    "jump": [r"\bjump(?:s|ing)?\b"],
    "run": [r"\brun(?:s|ning)?\b"],
    "walk": [r"\bwalk(?:s|ing)?\b"],
    "stand": [r"\bstand(?:s|ing)?\b"],
}

NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
}


def detect_action(text):
    text = text.lower()

    for action, patterns in ACTION_PATTERNS.items():
        if any(re.search(p, text) for p in patterns):
            return action

    return "stand"


def detect_character_count(text):
    text = text.lower()

    pattern = (
        r"\b(one|two|three|four|five|\d+)"
        r"\s+(?:people|persons|characters|"
        r"stick figures|stickmen)\b"
    )

    match = re.search(pattern, text)

    if not match:
        return 1

    value = match.group(1)
    count = NUMBER_WORDS.get(value, None)

    if count is None:
        count = int(value)

    return max(1, min(count, 5))


def detect_background(text):
    text = text.lower()

    if "forest" in text or "jungle" in text:
        return "forest"

    if "park" in text or "garden" in text:
        return "park"

    if "city" in text or "street" in text:
        return "city"

    return "plain"


def plan_scene(prompt, duration=6):
    if not prompt.strip():
        raise ValueError("Please enter a story prompt.")

    count = detect_character_count(prompt)

    # Split simple descriptions into clauses.
    clauses = re.split(r"[,.;]|\band\b", prompt.lower())

    detected = []

    for clause in clauses:
        action = detect_action(clause)

        if action != "stand":
            detected.append(action)

    if not detected:
        detected = [detect_action(prompt)]

    characters = []

    for i in range(count):
        action = detected[i % len(detected)]

        characters.append({
            "id": i,
            "action": action,
        })

    return {
        "prompt": prompt,
        "duration": max(3, min(int(duration), 30)),
        "background": detect_background(prompt),
        "characters": characters,
    }


if __name__ == "__main__":
    example = (
        "Three people are in a park. "
        "One walks, another waves, "
        "and the third looks around."
    )

    print(plan_scene(example))