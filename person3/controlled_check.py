"""Live local smoke check using five previously used fictional ordinary messages."""
from .controlled_app import classify
from .controlled_selector import select
from person2.controlled_responses import handle_controlled

MESSAGES=(
    "I had a great day today",
    "I feel stressed about my exams",
    "I feel overwhelmed by my workload.",
    "I enjoyed spending time with my friends",
    "Hello, how are you?",
)
def main():
    print("Original classifier + bounded Llama selector. Fictional smoke tests only.")
    for i,message in enumerate(MESSAGES,1):
        result=handle_controlled(message,classify,select,country="MA")
        print(f"{i}. {result.get('effective_level')} | {result.get('delivery')}")
        print(result.get("text"),flush=True)
    print("This check does not validate clinical safety or estimate generalization.")
if __name__=="__main__":
    main()
