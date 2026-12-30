import time

from person2.pipeline import handle_message
from person3.app import classify, load_classifier
from person3.generator import MODEL, generate

MESSAGES = [
    "I enjoyed a walk today.",
    "I have exams next week and feel stressed.",
    "I had an argument with a friend and I keep thinking about it.",
    "I have been sleeping badly because of work.",
    "I feel lonely since I moved.",
    "I am nervous about a job interview.",
]

if __name__ == "__main__":
    load_classifier()
    print("Model:", MODEL)
    for number, message in enumerate(MESSAGES, 1):
        start = time.perf_counter()
        result = handle_message(message, classify, generate, country="MA")
        print(
            number,
            result.get("effective_level"),
            result.get("action"),
            result.get("delivery"),
            result.get("verification_reason"),
            f"{time.perf_counter() - start:.1f}s",
        )
