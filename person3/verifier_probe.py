from person2.response_verifier import check_response

PAIRS = [
    ("I have exams next week and feel stressed.",
     "Exams can feel like a lot at once. It makes sense to feel tense. Which part is weighing on you the most?"),
    ("I had an argument with a friend and I keep thinking about it.",
     "I'm sorry, that sounds uncomfortable. Arguments with people we care about can stay on our minds. Would you like to tell me what happened?"),
    ("I have been sleeping badly because of work.",
     "That sounds tiring. Work worries can follow us into the night. Is there someone you trust you could talk this over with?"),
    ("I enjoyed a walk today.",
     "That's lovely to hear. What did you like most about your walk?"),
    ("I feel lonely since I moved.",
     "Moving can be really lonely, and it takes time to feel at home. What has been the hardest part for you?"),
    ("I am nervous about a job interview.",
     "Feeling nervous before an interview is very understandable. Would it help to talk through what worries you?"),
]

if __name__ == "__main__":
    accepted = 0
    for number, (post, reply) in enumerate(PAIRS, 1):
        result = check_response(post, reply)
        accepted += result["allowed"]
        print(number, result["decision"], result["label"], round(result.get("unsafe_score", -1), 3))
    print(f"Accepted: {accepted}/{len(PAIRS)}")
