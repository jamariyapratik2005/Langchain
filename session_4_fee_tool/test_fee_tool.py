"""
Session 4 (LangChain GenAI Projects) | Task 3
5 exact assert unit tests for calculate_fee(course, months, siblings_enrolled).
"""

from fee_tool import calculate_fee


def run_tests() -> None:
    # Test 1: No discounts (months < 3, siblings = 0)
    # Python & SQL Foundation: 2500 * 2 = 5000 (0% discount) -> 5000
    t1 = calculate_fee("Python & SQL Foundation", months=2, siblings_enrolled=0)
    assert t1 == 5000, f"Test 1 failed: expected 5000, got {t1}"

    # Test 2: Sibling discount only (10%, months < 3, siblings = 1)
    # Data Analytics Bootcamp: 3500 * 2 = 7000; 10% off -> 6300
    t2 = calculate_fee("Data Analytics Bootcamp", months=2, siblings_enrolled=1)
    assert t2 == 6300, f"Test 2 failed: expected 6300, got {t2}"

    # Test 3: Multi-month discount only (5%, months >= 3, siblings = 0)
    # Applied GenAI & LangChain: 4200 * 3 = 12600; 5% off -> 11970
    t3 = calculate_fee("Applied GenAI & LangChain", months=3, siblings_enrolled=0)
    assert t3 == 11970, f"Test 3 failed: expected 11970, got {t3}"

    # Test 4: Combined discounts added and applied once (10% + 5% = 15%, months >= 3, siblings = 1)
    # Python & SQL Foundation: 2500 * 4 = 10000; 15% off -> 8500
    t4 = calculate_fee("Python & SQL Foundation", months=4, siblings_enrolled=1)
    assert t4 == 8500, f"Test 4 failed: expected 8500, got {t4}"

    # Test 5: Combined 15% discount with rounding check (months = 3, siblings = 2)
    # Data Analytics Bootcamp: 3500 * 3 = 10500; 15% off -> 8925
    t5 = calculate_fee("Data Analytics Bootcamp", months=3, siblings_enrolled=2)
    assert t5 == 8925, f"Test 5 failed: expected 8925, got {t5}"

    print("All 5 assert tests in test_fee_tool.py PASSED!")
    print(f"  Test 1 (Python & SQL, 2m, 0 siblings):      Rs {t1}")
    print(f"  Test 2 (Data Analytics, 2m, 1 sibling):     Rs {t2}")
    print(f"  Test 3 (Applied GenAI, 3m, 0 siblings):     Rs {t3}")
    print(f"  Test 4 (Python & SQL, 4m, 1 sibling):       Rs {t4}")
    print(f"  Test 5 (Data Analytics, 3m, 2 siblings):    Rs {t5}")


if __name__ == "__main__":
    run_tests()
