from learning.grammar import observe_sentence

sentences = [
    "I am a musician.",
    "I am tired.",
    "You are cool.",
    "Music is good."
]

for sentence in sentences:
    result = observe_sentence(sentence)

    print("\nSentence:", sentence)

    if result:
        print("Pattern:", result["pattern"])
        print("Subject:", result["subject"])
        print("Verb:", result["verb"])
        print("Object:", result["object"])
        print("Complement:", result["complement"])
        print("Evidence:", result["evidence_count"])
    else:
        print("No reliable observation.")