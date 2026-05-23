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


# ------------------------
# main cleaner
# ------------------------

def clean_transcript(text: str) -> str:
    # 1. технічний мусор
    text = re.sub(r"Субтитры создавал DimaTorzok", "", text, flags=re.IGNORECASE)

    words = text.split()

    cleaned = []
    buffer = []

    for w in words:
        w = normalize_repeated_chars(w)

        # якщо слово саме по собі — повтор символів типу "аааааа"
        if re.fullmatch(r"(.)\1{4,}", w):
            continue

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