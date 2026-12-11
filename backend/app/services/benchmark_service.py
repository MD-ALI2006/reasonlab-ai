"""Authentic GSM8K test problems for the Dataset Explorer and Reward Lab."""

from __future__ import annotations

from typing import Any

GSM8K_VERIFIED_SAMPLES: list[dict[str, Any]] = [
    {
        "id": "gsm8k_test_0",
        "split": "test",
        "question": "Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?",
        "ground_truth": "18",
        "reference_solution": "Janet sells 16 - 3 - 4 = 9 duck eggs a day. She makes 9 * 2 = $18 every day at the farmer’s market.",
        "raw_answer": "Janet sells 16 - 3 - 4 = 9 duck eggs a day.\nShe makes 9 * 2 = $18 every day at the farmer’s market.\n#### 18",
    },
    {
        "id": "gsm8k_test_1",
        "split": "test",
        "question": "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?",
        "ground_truth": "3",
        "reference_solution": "It takes 2/2 = 1 bolt of white fiber, so the total amount of fabric is 2 + 1 = 3 bolts of fiber.",
        "raw_answer": "It takes 2/2 = 1 bolt of white fiber\nSo the total amount of fabric is 2+1 = 3 bolts of fiber\n#### 3",
    },
    {
        "id": "gsm8k_test_2",
        "split": "test",
        "question": "Josh decides to try flipping a house. He buys a house for $80,000 and then puts in $50,000 in repairs. This increased the value of the house by 150%. How much profit did he make?",
        "ground_truth": "70000",
        "reference_solution": "The cost of the house and repairs came out to 80,000 + 50,000 = $130,000. He increased the value of the house by 80,000 * 1.5 = $120,000. So the new value of the house is 120,000 + 80,000 = $200,000. So he made a profit of 200,000 - 130,000 = $70,000.",
        "raw_answer": "The cost of the house and repairs came out to 80,000+50,000=$130,000\nHe increased the value of the house by 80,000*1.5=120,000\nSo the new value of the house is 120,000+80,000=$200,000\nSo he made a profit of 200,000-130,000=$70,000\n#### 70000",
    },
    {
        "id": "gsm8k_test_3",
        "split": "test",
        "question": "James decides to run 3 sprints 3 times a week. He runs 60 meters each sprint. How many total meters does he run a week?",
        "ground_truth": "540",
        "reference_solution": "He sprints 3 * 3 = 9 times. So he runs 9 * 60 = 540 meters.",
        "raw_answer": "He sprints 3*3=9 times\nSo he runs 9*60=540 meters\n#### 540",
    },
    {
        "id": "gsm8k_test_4",
        "split": "test",
        "question": "Every day, Wendi feeds each of her chickens three cups of mixed chicken feed, containing seeds, mealworms and veggies to help keep them healthy. She gives the chickens their feed in three separate meals. In the morning, she gives her flock of chickens 15 cups of feed. In the afternoon, she gives her flock of chickens 25 cups of feed. How many cups of feed does she need to give her chickens in the final meal of the day if the size of Wendi's flock is 20 chickens?",
        "ground_truth": "20",
        "reference_solution": "If each chicken eats 3 cups of feed per day, then for 20 chickens they would need 3 * 20 = 60 cups of feed per day. Remaining for final meal: 60 - 15 - 25 = 20 cups.",
        "raw_answer": "If each chicken eats 3 cups of feed per day, then for 20 chickens they would need 3*20=60 cups of feed per day.\nIn the morning, she feeds her flock 15 cups of feed.\nIn the afternoon, she feeds her flock 25 cups of feed.\nIn the final meal of the day, she needs to feed them 60-15-25=20 cups of feed.\n#### 20",
    },
    {
        "id": "gsm8k_test_5",
        "split": "test",
        "question": "Toulouse has twice as many sheep as Charleston. Charleston has 4 times as many sheep as Seattle. How many sheep do Toulouse, Charleston, and Seattle have together if Seattle has 20 sheep?",
        "ground_truth": "260",
        "reference_solution": "Charleston has 4 * 20 = 80 sheep. Toulouse has 2 * 80 = 160 sheep. Together they have 20 + 80 + 160 = 260 sheep.",
        "raw_answer": "If Seattle has 20 sheep, Charleston has 4 * 20 sheep = 80 sheep\nToulouse has twice as many sheep as Charleston, which is 2 * 80 sheep = 160 sheep\nTogether, the three have 20 + 160 + 80 = 260 sheep\n#### 260",
    },
]


def get_benchmark_samples() -> list[dict[str, Any]]:
    return GSM8K_VERIFIED_SAMPLES
