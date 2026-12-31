"""Local academic prototype with real original classifier and real Ollama selector."""
import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED","False")
import logging
from functools import lru_cache
from person2.controlled_responses import handle_controlled
from person3.controlled_selector import select

@lru_cache(maxsize=1)
def load_classifier():
    from risk_classifier import RiskClassifier
    return RiskClassifier()

def classify(message):
    return load_classifier().predict(message)

def respond(message,history):
    result=handle_controlled(message,classify,select,country="MA")
    logging.info("level=%s action=%s delivery=%s",result.get("effective_level"),result.get("action"),result.get("delivery"))
    return result["text"]

def main():
    import gradio as gr
    logging.basicConfig(level=logging.INFO)
    load_classifier()
    description=("**Local academic prototype — not a healthcare service.** "
                 "For fictional classroom test messages only. English only; messages assessed separately. "
                 "The original risk classifier can misclassify messages. Llama selects from a fixed candidate "
                 "response bank; it does not write a free-form answer. No emergency dispatch or human monitoring. "
                 "Do not enter personal or sensitive information.")
    gr.ChatInterface(respond,title="Mental health support prototype",description=description).launch(
        share=False,server_name="127.0.0.1")

if __name__=="__main__":
    main()
