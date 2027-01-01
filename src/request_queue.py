"""A queue in front of the GPU, for many users at the same time.

    requests = RequestQueue(answer)                       # answer(content, budget) runs in a thread, one per GPU
    future = requests.submit(content, images, budget=8)   # returns at once
    future.result()

The time budget of a request starts when it is submitted, so the time in the queue counts. The request whose budget ends
first is answered first. Requests share the time in proportion to their images: three equal ones get a third each. If a
new request arrives, the running one gets less time from then on, and its scheduler changes to smaller sub-models.
"""
import itertools
import threading
import time
from bisect import insort
from concurrent.futures import Future


class Budget:
    """`budget()` is the time in seconds that a running request should use in total. It can only become shorter.

    `budget.latest` does not change: an answer after this time is too late.
    """

    def __init__(self, images, end):
        self.images, self.start, self.end = images, time.perf_counter(), end
        self.latest = end - self.start

    def __call__(self):
        return self.end - self.start

    def images_left(self, now):
        """An estimate from the time that is left."""
        return self.images * (self.end - now) / (self.end - self.start) if self.end > now else 0


class RequestQueue:
    def __init__(self, *workers, seconds_per_image=0.0):
        """
        workers              one function answer(content, budget) for every GPU
        seconds_per_image    time of the smallest sub-model; a running request keeps at least the time that it needs with it
        """
        self.workers, self.seconds_per_image = len(workers), seconds_per_image
        self.waiting = []                                       # (end of the budget, number, images, content, future)
        self.running = []                                       # a Budget for every request that is being answered
        self.numbers = itertools.count()
        self.changed = threading.Condition()
        for answer in workers:
            threading.Thread(target=self._work, args=(answer,), daemon=True).start()

    def submit(self, content, images=0, budget=0.0):
        """Without images and budget, the content is only a short task: it comes next and takes no time from the others."""
        future = Future()
        with self.changed:
            insort(self.waiting, (time.perf_counter() + budget, next(self.numbers), images, content, future))
            self._divide_time()
            self.changed.notify()
        return future

    def _divide_time(self):
        """Shorten the running requests, so that all waiting ones can be answered before their ends as well."""
        now = time.perf_counter()
        left = [budget.images_left(now) for budget in self.running]
        for budget, images in zip(self.running, left):
            total, keep = sum(left), images * self.seconds_per_image
            for end, _, others, *_ in self.waiting:
                if images and others and end > now:
                    total += others
                    budget.end = min(budget.end, now + max(keep, (end - now) * self.workers * images / total))

    def _work(self, answer):
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.waiting)
                end, _, images, content, future = self.waiting.pop(0)
                budget = Budget(images, end)
                self.running.append(budget)
                self._divide_time()
            try:
                future.set_result(answer(content, budget))
            except Exception as error:
                future.set_exception(error)
            with self.changed:
                self.running.remove(budget)
