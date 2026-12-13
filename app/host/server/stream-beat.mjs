/**
 * A quiet NDJSON answer stays open (#4878). A chat turn can say nothing for minutes (the model reads a long prompt, a tool
 * runs, an approval waits), and the desktop's web view gives up on a request that has been silent for 60 seconds ("Load failed")
 * while the turn goes on in the background. A beat frame, the same `{"type":"beat"}` the Time-skip stream uses and the chat
 * consumer ignores, goes out every 15 seconds. It changes nothing else: a client that goes away still cancels (or detaches
 * from) its turn through the response's own close, exactly as before, and the timer ends on finish, on close and on stop().
 */
export const BEAT_MS = 15_000;
const BEAT_LINE = `${JSON.stringify({ type: 'beat' })}\n`;

/** The interval (a tester may shorten it: STRATA_STREAM_BEAT_MS); anything that is not a sensible number is the default. */
export function beatInterval(env = process.env) {
  const raw = env && typeof env === 'object' ? env.STRATA_STREAM_BEAT_MS : undefined;
  const n = Number(raw);
  return Number.isFinite(n) && n >= 20 && n <= 60_000 ? n : BEAT_MS;
}

/** Start beating on `res`. Returns stop(), which is safe to call more than once. */
export function keepStreamAlive(res, { ms = beatInterval() } = {}) {
  if (!res || res.writableEnded || res.destroyed) return () => {};
  const intervalMs = Number.isFinite(ms) && ms >= 20 && ms <= 60_000 ? Math.floor(ms) : BEAT_MS;
  let timer = setInterval(() => {
    if (res.writableEnded || res.destroyed) { stop(); return; }
    try { res.write(BEAT_LINE); } catch { stop(); }
  }, intervalMs);
  timer.unref?.();
  const detach = (event, fn) => {
    if (typeof res.off === 'function') res.off(event, fn);
    else if (typeof res.removeListener === 'function') res.removeListener(event, fn);
  };
  function stop() {
    if (timer === null) return;
    clearInterval(timer);
    timer = null;
    detach('finish', stop);
    detach('close', stop);
    detach('error', stop);
  }
  res.once?.('finish', stop);
  res.once?.('close', stop);
  res.once?.('error', stop);
  return stop;
}
