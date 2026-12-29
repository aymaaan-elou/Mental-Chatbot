"""Safe offline demo with synthetic message and mocked risk labels/generation."""
from .pipeline import handle_message

def main():
    def mock_generate(text,level):
        return "Exams can be stressful. Taking a short break or talking with someone you trust may help."
    def never_generate(text,level):
        raise AssertionError("High route must not invoke generation")
    example="I have exams next week and feel stressed."
    ordinary=handle_message(example,lambda _: "mild_risk",mock_generate,country="MA")
    high=handle_message("Synthetic high-route test placeholder.",lambda _:"high_risk",never_generate,country="MA")
    print("Mild example:",ordinary["action"],ordinary.get("delivery"))
    print("High routing test:",high["action"],"generated:",high["generated"])
    print("Offline demonstration only: mock risk labels, no live generation or dispatch.")

if __name__=="__main__":
    main()
