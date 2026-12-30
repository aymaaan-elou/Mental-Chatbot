import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import logging
from functools import lru_cache

import gradio as gr

from person2.pipeline import handle_message
from person3.generator import generate

DESCRIPTION = (
    "**Academic prototype. This is not a healthcare professional and it does not give medical advice.** "
    "It has not been clinically validated and nobody is contacted on your behalf. "
    "English only. Each message is assessed on its own. Do not share personal information.\n\n"
    "If you are in immediate danger in Morocco, call 150 for an ambulance."
)


@lru_cache(maxsize=1)
def load_classifier():
    from risk_classifier import RiskClassifier

    return RiskClassifier()


def classify(message):
    return load_classifier().predict(message)


def respond(message, history):
    result = handle_message(message, classify, generate, country="MA")
    logging.info(
        "level=%s action=%s delivery=%s",
        result.get("effective_level"),
        result.get("action"),
        result.get("delivery"),
    )
    return result["text"]


def build_app():
    return gr.ChatInterface(respond, title="Mental health support prototype", description=DESCRIPTION)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    load_classifier()
    build_app().launch(share=False)
