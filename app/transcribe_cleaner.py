import re
import sys
from pathlib import Path


# ------------------------
# helpers
# ------------------------

def normalize_repeated_chars(word: str) -> str:
    # будь-які повтори символів: стааааааа → ста...
    return re.sub(r"(.)\1{4,}", r"\1...", word)


def collapse_repeated_words(words):
    result = []
    prev = None
    count = 0

    for w in words:
        if w == prev:
            count += 1
        else:
            count = 1
            prev = w

        if count <= 2:
            result.append(w)

    return result


def is_noise_block(words):
    if len(words) < 10:
        return False

    unique = set(words)

    # якщо дуже мало унікальних слів → це шум
    if len(unique) <= max(2, len(words) * 0.1):
        return True

    return False


def _collapse_hyphen_loop(word: str) -> str:
    """Collapse a hyphen-joined repetition loop inside a single token.

    Parakeet/Whisper often emits a "song" or stuck section as one giant
    hyphen-joined blob, e.g.:

        Ващи-клуби-веча-клуби-веча-клуби-веча-... (repeats dozens of times)

    Because there are no spaces, the whole run is a single token that the
    whitespace-based noise logic never sees.  If a token is long enough and
    is built from very few distinct syllables (high redundancy = a loop),
    keep only the distinct units in their first-appearance order.
    """
    if "-" not in word:
        return word

    parts = word.split("-")
    n = len(parts)

    # too short to be a meaningful loop — leave untouched
    if n < 8:
        return word

    distinct = []
    seen = set()
    for p in parts:
        if p and p not in seen:
            seen.add(p)
            distinct.append(p)

    # require strong redundancy: many parts but very few distinct ones
    if len(distinct) >= 2 and n >= len(distinct) * 3:
        return "-".join(distinct)

    return word


def _collapse_sequence_loops(words, max_period=8, min_repeat=3):
    """Collapse runs where a short sequence of tokens repeats consecutively.

    Handles space-separated alternating / n-gram loops that the single-word
    `collapse_repeated_words` misses, e.g.:

        "клуби веча клуби веча клуби веча ..."  ->  "клуби веча"

    A run is collapsed to a single copy of its repeated unit.  This is the
    "obvious repetition of the same short thing many times" that trips up
    downstream LLMs (they latch onto it and loop forever).
    """
    n = len(words)
    if n < min_repeat * 2:
        return words

    out = []
    i = 0
    while i < n:
        best = None  # (span_tokens, end_index, period_len, start_index)

        # allow a small lead-in before the loop starts (e.g. "Ващи " + loop)
        for start in range(i, min(n, i + max_period + 1)):
            remaining = n - start
            if remaining < min_repeat * 2:
                break
            for p in range(2, min(max_period, remaining) + 1):
                unit = words[start:start + p]
                k = 1
                while (
                    start + (k + 1) * p <= n
                    and words[start + k * p: start + (k + 1) * p] == unit
                ):
                    k += 1
                if k >= min_repeat:
                    span = k * p
                    if best is None or span > best[0]:
                        best = (span, start + span, p, start)

        if best is None:
            out.append(words[i])
            i += 1
        else:
            span, end, p, start = best
            # keep the lead-in, then a single copy of the repeated unit
            out.extend(words[i:start])
            out.extend(words[start:start + p])
            i = end

    return out


def _collapse_glued_loop(word, max_unit=10, min_repeat=4, min_len=14):
    """Collapse a glued (no-space, no-hyphen) repetition loop in one token.

    Parakeet/Whisper occasionally get stuck and emit ONE giant token with a
    short syllable sequence repeated to infinity and no spaces, e.g.::

        Сатангхангхиакхиакхиакхиакхиакх...   (single token, "иакх" x N)

    The whitespace rules (`collapse_repeated_words`, `_collapse_sequence_loops`,
    `is_noise_block`) and the hyphen rule (`_collapse_hyphen_loop`) never fire
    because there are no spaces or hyphens anywhere.  If a token is long enough
    and its tail is >=min_repeat copies of the same short unit, keep the
    prefix plus a single copy of that unit.
    """
    n = len(word)
    if n < min_len:
        return word

    for p in range(1, min(max_unit, n // min_repeat) + 1):
        # find how many full copies of the trailing unit directly precede the end
        unit = word[-p:]
        k = 1
        end = n
        while end - p >= 0 and word[end - p:end] == unit:
            k += 1
            end -= p
        if k >= min_repeat:
            return word[:end] + unit

    return word


# ------------------------
# main cleaner
# ------------------------

def clean_transcript(text: str) -> str:
    # 1. технічний мусор
    text = re.sub(r"Субтитры создавал DimaTorzok", "", text, flags=re.IGNORECASE)

    words = text.split()

    # 2. normalize each word: char-repeats, drop pure-noise words,
    #    collapse hyphen-joined loops, and collapse glued (no-space) loops
    normalized = []
    for w in words:
        w = normalize_repeated_chars(w)
        if re.fullmatch(r"(.)\1{4,}", w):
            continue
        normalized.append(_collapse_glued_loop(_collapse_hyphen_loop(w)))

    # 3. collapse space-separated repetition loops across the whole sequence
    words = _collapse_sequence_loops(normalized)

    # 4. legacy noise-block + consecutive-dup collapse (30-word buffers)
    cleaned = []
    buffer = []
    for w in words:
        buffer.append(w)
        if len(buffer) >= 30:
            if not is_noise_block(buffer):
                buffer = collapse_repeated_words(buffer)
                cleaned.extend(buffer)
            buffer = []

    # хвіст
    if buffer:
        if not is_noise_block(buffer):
            buffer = collapse_repeated_words(buffer)
            cleaned.extend(buffer)

    text = " ".join(cleaned)

    # структура
    text = re.sub(r"([.!?])\s+", r"\1\n", text)

    # пробіли
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ------------------------
# IO
# ------------------------

def process_file(input_path: Path, output_path: Path):
    text = input_path.read_text(encoding="utf-8", errors="ignore")
    cleaned = clean_transcript(text)

    output_path.write_text(cleaned, encoding="utf-8")

    print("\n===== CLEANED TEXT =====\n")
    print(cleaned[:2000])
    print("\n===== END =====\n")

    print(f"Saved: {output_path}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python clean.py input.txt [output.txt]")
        return

    input_path = Path(sys.argv[1])

    if len(sys.argv) > 2:
        output_path = Path(sys.argv[2])
    else:
        output_path = input_path.with_name(input_path.stem + ".clean.txt")

    process_file(input_path, output_path)


if __name__ == "__main__":
    main()
