"""Load test for the recommendation API.

Run headless (see benchmark/run.sh). Simulated user behavior: 90% of
requests hit known users spread across the ID space, 10% hit unknown
users to exercise the cold fallback path, matching a plausible mix of
logged-in traffic and fresh signups.
"""

import random

from locust import HttpUser, task, between


class RecommendationUser(HttpUser):
    wait_time = between(0.05, 0.2)

    @task(9)
    def known_user(self):
        uid = random.randint(0, 1999)
        self.client.get(f"/recommendations/{uid}?k=10", name="/recommendations/known")

    @task(1)
    def unknown_user(self):
        uid = random.randint(100000, 200000)
        self.client.get(f"/recommendations/{uid}?k=10", name="/recommendations/unknown")
