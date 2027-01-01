// The online scheduler of src/scheduler.py and a simulated GPU. tests/test_page.py compares it with Python.

/** Chooses the sub-model of every mini-batch, so that as many images as possible are answered correctly in time. */
export class OnlineScheduler {
  constructor(accuracy, seconds, batches, budget, alpha = 0.1, reserve = 0.005) {
    Object.assign(this, { p: accuracy, t: seconds, left: batches, end: budget * (1 - reserve), alpha, c: 1 });
    this.fastest = seconds.indexOf(Math.min(...seconds));
    this.pairs = [];
    for (const i of seconds.keys()) {
      for (const j of seconds.keys()) {
        if (seconds[i] > seconds[j] && accuracy[i] > accuracy[j]) this.pairs.push([i, j]);
      }
    }
  }

  /** The sub-model for the next mini-batch, `now` seconds after the start of the request. */
  next(now) {
    const { p, t, left: n } = this;
    const time = (this.end - now) / this.c;
    let best = -1, choice = this.fastest;
    for (let i = 0; i < p.length; i++) {                     // one sub-model only; what does not fit is dropped
      const count = Math.min(n, Math.trunc(time / t[i]));
      if (count > 0 && count * p[i] > best) [best, choice] = [count * p[i], i];
    }
    for (const [i, j] of this.pairs) {                       // `count` mini-batches on the larger one, the rest on j
      const count = Math.trunc((time - n * t[j]) / (t[i] - t[j]));
      const value = count * p[i] + (n - count) * p[j];
      if (count > 0 && count < n && value > best) [best, choice] = [value, j];
    }
    return choice;
  }

  /** Report that a mini-batch on sub-model i took `seconds`. */
  done(i, seconds) {
    this.left -= 1;
    this.c += this.alpha * (seconds / this.t[i] - this.c);
  }
}

/**
 * Scheduling by image: sub-model j answers everything, then sub-model i corrects the least certain answers.
 * network.curves["i,j"] is the accuracy after 0 %, 1 %, ... 100 % of the images have been corrected.
 * Returns [i, j], or null if the online scheduler is expected to be better.
 */
export function choosePair(network, batches, budget, reserve = 0.005) {
  const time = budget * (1 - reserve), { seconds } = network;
  let pair = null, best = serve(network, batches, time, 1, onlineChoice(network, batches, time), undefined, false).accuracy;
  for (const [key, curve] of Object.entries(network.curves)) {
    const [i, j] = key.split(",").map(Number), left = time - batches * seconds[j];
    if (left < 0) continue;
    const value = correctedAccuracy(curve, left / (batches * seconds[i]));
    if (value > best) [pair, best] = [[i, j], value];
  }
  return pair;
}

export function correctedAccuracy(curve, share) {
  const place = Math.min(1, share) * (curve.length - 1), k = Math.floor(place);
  return curve[k] + (place - k) * ((curve[k + 1] ?? curve[k]) - curve[k]);
}

function onlineChoice(network, batches, budget) {
  const scheduler = new OnlineScheduler(network.accuracy, network.seconds, batches, budget, 0.1, 0);
  let last = null, before = 0;
  return now => {
    if (last !== null) scheduler.done(last, now - before);
    before = now;
    return (last = scheduler.next(now));
  };
}

/** Small random differences between the mini-batches, the same for every method. */
function jitter(k, size = 0.03) {
  const x = Math.sin(12.9898 * (k + 1)) * 43758.5453;
  return 1 + size * (2 * (x - Math.floor(x)) - 1);
}

/**
 * Serve a request on a simulated GPU. A mini-batch takes `slowdown` times the planned seconds.
 * choose(now, k) returns the sub-model of mini-batch k. Mini-batches that end too late count as wrong.
 */
function serve(network, batches, budget, slowdown, choose, report = () => {}, uneven = true) {
  const steps = [], used = network.rates.map(() => 0);
  let now = 0, correct = 0;
  for (let k = 0; k < batches; k++) {
    const i = choose(now, k), seconds = network.seconds[i] * slowdown * (uneven ? jitter(k) : 1);
    if (now + seconds > budget) break;
    now += seconds;
    correct += network.accuracy[i];
    used[i] += 1;
    steps.push({ model: i, end: now });
    report(i, seconds);
  }
  return { steps, used, done: steps.length, seconds: now, accuracy: correct / batches };
}

export function serveOnline(network, batches, budget, slowdown = 1) {
  const scheduler = new OnlineScheduler(network.accuracy, network.seconds, batches, budget);
  return serve(network, batches, budget, slowdown, now => scheduler.next(now), (i, s) => scheduler.done(i, s));
}

export function serveAlone(network, model, batches, budget, slowdown = 1) {
  return serve(network, batches, budget, slowdown, () => model);
}

export function serveByImage(network, batches, budget, slowdown = 1) {
  const pair = choosePair(network, batches, budget);
  if (!pair) return serveOnline(network, batches, budget, slowdown);
  const [large, small] = pair, run = serve(network, 2 * batches, budget, slowdown, (now, k) => k < batches ? small : large);
  const refined = run.used[large], done = Math.min(batches, run.used[small]);
  const accuracy = done < batches ? done * network.accuracy[small] / batches
    : correctedAccuracy(network.curves[pair.join()], refined / batches);
  return { ...run, done, refined, accuracy, pair };
}
