from transformers import pipeline

# Load BERT model for intent classification
classifier = pipeline("zero-shot-classification",
                      model="facebook/bart-large-mnli")

# Career roles and required skills
career_skills = {
    "Data Scientist": ["Python", "SQL", "Machine Learning", "Statistics", "Deep Learning"],
    "Data Analyst": ["Excel", "SQL", "Power BI", "Python", "Statistics"],
    "Web Developer": ["HTML", "CSS", "JavaScript", "React"]
}

# Available intents
intents = ["Career Guidance", "Skill Gap Analysis", "Course Recommendation"]

# Known skills list
known_skills = [
    "Python", "SQL", "Machine Learning", "Statistics",
    "Deep Learning", "Excel", "Power BI", "HTML",
    "CSS", "JavaScript", "React"
]

def extract_skills(user_input):
    found_skills = []
    for skill in known_skills:
        if skill.lower() in user_input.lower():
            found_skills.append(skill)
    return found_skills

def chatbot():
    print("Career Guidance Chatbot")
    print("Type 'exit' to stop")

    while True:
        user_input = input("\nYou: ")

        if user_input.lower() == "exit":
            print("Bot: Goodbye!")
            break

        # Intent Detection
        result = classifier(user_input, intents)
        intent = result['labels'][0]

        # Skill Extraction
        user_skills = extract_skills(user_input)

        # Career Role Detection
        role_found = None
        for role in career_skills:
            if role.lower() in user_input.lower():
                role_found = role
                break

        if role_found:
            required = career_skills[role_found]
            missing = [skill for skill in required if skill not in user_skills]

            print(f"Bot: You want to become a {role_found}")
            print(f"Bot: Your skills: {user_skills}")

            if missing:
                print(f"Bot: Missing skills: {missing}")
                print("Bot: Focus on learning these skills.")
            else:
                print("Bot: Great! You already have most required skills.")

        else:
            print(f"Bot: Detected Intent -> {intent}")
            print("Bot: Please mention your target career role.")

chatbot()
