"""Console entry point and compatibility exports."""
from config import AMBIGUOUS_WORDS, MAX_REQUIREMENTS, MAX_WORDS
from conflict_detector import conflict_detection
from duplicate_detector import duplicate_detection
from quality_scorer import quality_score
from requirement_classifier import classify_requirement
from requirement_validator import validate_requirement
def generate_suggestion(issue, value=""):
    if issue == "Ambiguity":
        return AMBIGUOUS_WORDS.get(value.casefold(), "Use measurable wording.")
    suggestions = {
        "Missing Actor": "Specify who performs the action.",
        "Missing Action": "Add a clear action using a verb.",
        "Missing Object": "Specify the target of the action.",
        "Multiple Actions": "Split independent actions into separate requirements.",
        "Word Limit": f"Keep the requirement within {MAX_WORDS} words.",
    }
    return suggestions.get(issue, "Review this requirement.")
def generate_report(requirements):
    print("=" * 70)
    print("AI-BASED SOFTWARE REQUIREMENTS ANALYSIS SYSTEM")
    print("=" * 70)
    for index, text in enumerate(requirements, start=1):
        print(f"\nREQ-{index:03}: {text}")
        print(f"Category: {classify_requirement(text)}")
        issues = validate_requirement(text)
        if not issues:
            print("Status: VALID REQUIREMENT")
        for issue, evidence in issues:
            print(f"- {issue}: {evidence}")
            print(f"  Suggestion: {generate_suggestion(issue, evidence)}")
    print(f"\nExact duplicates: {len(duplicate_detection(requirements))}")
    print(f"Conflicts: {len(conflict_detection(requirements))}")
    print(f"Heuristic score: {quality_score(requirements)}/100")
def main():
    while True:
        try:
            count = int(input(f"Enter number of requirements (1-{MAX_REQUIREMENTS}): "))
        except ValueError:
            print("Enter a whole number.")
            continue
        if 1 <= count <= MAX_REQUIREMENTS:
            break
        print(f"Enter a number between 1 and {MAX_REQUIREMENTS}.")
    requirements = [
        input(f"Enter Requirement {index + 1}: ").strip()
        for index in range(count)]
    generate_report(requirements)
if __name__ == "__main__":
    main()
