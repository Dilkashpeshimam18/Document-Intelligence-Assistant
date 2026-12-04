from retrieval.query_decomposer import QueryDecomposer
from dotenv import load_dotenv

load_dotenv()


def main():
    decomposer = QueryDecomposer(max_subqueries=3)

    test_questions = [
        {
            "name": "Simple factual question",
            "question": "What is machine learning?",
            "expected_simple": True,
        },
        {
            "name": "Simple definition",
            "question": "What is overfitting?",
            "expected_simple": True,
        },
        {
            "name": "Comparison question",
            "question": "Compare supervised and unsupervised learning.",
            "expected_simple": False,
        },
        {
            "name": "Difference question",
            "question": "What is the difference between classification and regression?",
            "expected_simple": False,
        },
        {
            "name": "Relationship question",
            "question": "Explain the relationship between overfitting and regularization.",
            "expected_simple": False,
        },
        {
            "name": "Multi-part question",
            "question": "Explain training, validation, and test datasets.",
            "expected_simple": False,
        },
    ]

    print("\nQUERY DECOMPOSITION CLASSIFICATION TESTS")
    print("=" * 65)

    for test in test_questions:
        actual_simple = decomposer._is_simple_query(test["question"])

        passed = actual_simple == test["expected_simple"]

        print(f"\nTest: {test['name']}")
        print("Question:", test["question"])
        print("Expected simple:", test["expected_simple"])
        print("Actual simple:", actual_simple)
        print("Status:", "PASSED" if passed else "FAILED")

    print("\n\nQUERY DECOMPOSITION EXECUTION TESTS")
    print("=" * 65)

    for test in test_questions:

        subqueries = decomposer.decompose(test["question"])

        if not test["expected_simple"] and subqueries == [test["question"]]:
            print("\nWARNING: Complex query returned unchanged.")
            print("This may indicate an LLM failure or fallback.")

        passed = (
            isinstance(subqueries, list)
            and len(subqueries) >= 1
            and len(subqueries) <= decomposer.max_subqueries
            and all(isinstance(query, str) and query.strip() for query in subqueries)
        )

        if test["expected_simple"]:
            passed = passed and subqueries == [test["question"]]

        print(f"\nTest: {test['name']}")
        print("Original:", test["question"])
        print("Subqueries:", subqueries)
        print("Subquery count:", len(subqueries))
        print("Status:", "PASSED" if passed else "FAILED")

    print("\nQuery decomposition testing completed.")


if __name__ == "__main__":
    main()
