"""Service for detecting LLM hallucinations in formatted text."""

import re
from typing import Optional, Tuple


class HallucinationDetector:
    """Detects hallucinations by finding long repetitive patterns."""

    # Minimum length of repetition to consider as hallucination
    MIN_REPETITION_LENGTH = 100  # characters
    MIN_PATTERN_LENGTH = 10  # minimum pattern length to search for

    @staticmethod
    def detect_repetition(text: str) -> Tuple[bool, Optional[str], int]:
        """
        Detect if text contains long repetitive patterns.

        Args:
            text: Text to analyze

        Returns:
            Tuple of (is_hallucination, repeated_pattern, repetition_count)
        """
        if len(text) < HallucinationDetector.MIN_REPETITION_LENGTH:
            return False, None, 0

        # Clean text: remove whitespace variations for pattern matching
        cleaned = re.sub(r'\s+', ' ', text.lower().strip())

        # Try different pattern lengths (from longer to shorter)
        for pattern_len in range(50, HallucinationDetector.MIN_PATTERN_LENGTH - 1, -5):
            # Extract a candidate pattern from the middle of the text
            mid_point = len(cleaned) // 2
            if mid_point + pattern_len > len(cleaned):
                continue

            candidate = cleaned[mid_point:mid_point + pattern_len]

            # Skip if pattern is too short or contains only whitespace
            if len(candidate.strip()) < HallucinationDetector.MIN_PATTERN_LENGTH:
                continue

            # Count how many times this pattern repeats consecutively
            count = 0
            pos = 0
            while pos < len(cleaned):
                idx = cleaned.find(candidate, pos)
                if idx == -1:
                    break
                # Check if this occurrence is consecutive (within 5 chars)
                if pos == 0 or idx - pos <= len(candidate) + 5:
                    count += 1
                    pos = idx + len(candidate)
                else:
                    break

            # If pattern repeats 3+ times and total length > MIN_REPETITION_LENGTH
            if count >= 3 and count * len(candidate) >= HallucinationDetector.MIN_REPETITION_LENGTH:
                # Extract the actual repeated text from original (preserving case)
                original_pattern = text[text.lower().find(candidate):text.lower().find(candidate) + len(candidate)]
                return True, original_pattern, count

        return False, None, 0

    @staticmethod
    def check_stream_buffer(buffer: str) -> Tuple[bool, Optional[str], int]:
        """
        Check accumulated stream buffer for hallucination patterns.

        Args:
            buffer: Accumulated text from stream

        Returns:
            Tuple of (is_hallucination, repeated_pattern, repetition_count)
        """
        return HallucinationDetector.detect_repetition(buffer)
