"""The queue in front of the GPU: order, time in the queue, division of the time."""
import threading
import time
import unittest

from src.request_queue import RequestQueue


class Requests(unittest.TestCase):
    """The worker does nothing until its time is used up. It returns the start and the end of every request."""

    def answer(self, content, budget):
        if content == "error":
            raise ValueError("no images")
        begin = time.perf_counter()
        while content != "short task" and time.perf_counter() - begin < budget():
            time.sleep(.001)
        return begin - self.start, time.perf_counter() - self.start

    def serve(self, *requests, workers=1, **options):
        """requests: (seconds after the start, content, images, budget)"""
        queue, futures = RequestQueue(*[self.answer] * workers, **options), []
        self.start = time.perf_counter()
        for begin, content, images, budget in requests:
            time.sleep(max(0, self.start + begin - time.perf_counter()))
            futures.append(queue.submit(content, images, budget))
        return [future.result(5) for future in futures]

    def check(self, answers, *expected):
        for answer, times in zip(answers, expected, strict=True):
            for value, target in zip(answer, times):
                self.assertAlmostEqual(value, target, delta=.05)

    def test_equal_requests_share_the_time(self):
        self.check(self.serve(*[(0, k, 100, .9) for k in range(3)]), (0, .3), (.3, .6), (.6, .9))

    def test_large_requests_get_more_time(self):
        self.check(self.serve((0, 0, 300, .8), (0, 1, 100, .8)), (0, .6), (.6, .8))

    def test_a_running_request_gives_time_to_a_new_one(self):
        self.check(self.serve((0, 0, 100, .8), (.4, 1, 50, .8)), (0, .8), (.8, 1.2))      # enough time for both
        self.check(self.serve((0, 0, 100, .8), (.4, 1, 50, .4)), (0, .6), (.6, .8))       # half of the images are left

    def test_a_running_request_keeps_the_time_it_needs(self):
        self.check(self.serve((0, 0, 100, .8), (0, 1, 900, .8), seconds_per_image=.004), (0, .4), (.4, .8))

    def test_first_end_first_and_short_tasks_before(self):
        answers = self.serve((0, 0, 100, .2), (.05, 1, 100, 2), (.05, 2, 100, .9), (.05, "short task", 0, 0))
        self.check(answers[:1], (0, .2))
        self.check(answers[3:], (.2, .2))
        self.assertLess(answers[2][1], answers[1][0] + .01)

    def test_two_workers(self):
        self.check(self.serve((0, 0, 100, .4), (0, 1, 100, .4), workers=2), (0, .4), (0, .4))

    def test_errors_reach_the_sender(self):
        with self.assertRaises(ValueError):
            self.serve((0, "error", 100, 1))


if __name__ == "__main__":
    unittest.main()
