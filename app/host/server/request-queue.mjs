/** One active inference request; queued work is cancellable and never survives host exit. */
export class RequestQueue {
  #head = null;
  #tail = null;
  #waiting = 0;
  #active = false;
  constructor(onChange = () => {}) { this.onChange = onChange; }
  get waiting() { return this.#waiting; }

  #notify() {
    // Telemetry is not part of inference admission. An unavailable observer
    // must not strand an active request or discard the next queued entry.
    try { this.onChange(this.waiting); } catch {}
  }
  #append(entry) {
    entry.prev=this.#tail;
    if(this.#tail)this.#tail.next=entry;
    else this.#head=entry;
    this.#tail=entry;
    entry.queued=true;
    this.#waiting++;
  }
  #unlink(entry) {
    if(!entry.queued)return false;
    if(entry.prev)entry.prev.next=entry.next;
    else this.#head=entry.next;
    if(entry.next)entry.next.prev=entry.prev;
    else this.#tail=entry.prev;
    entry.queued=false;
    entry.prev=entry.next=null;
    this.#waiting--;
    return true;
  }
  run(signal, task) {
    return new Promise((resolve, reject) => {
      const entry = { signal, task, resolve, reject, abort: null, prev:null, next:null, queued:false };
      entry.abort = () => {
        if(!this.#unlink(entry))return;
        reject(signal.reason ?? new DOMException('Request cancelled', 'AbortError'));
        this.#notify();
      };
      if (signal.aborted) { reject(signal.reason); return; }
      signal.addEventListener('abort', entry.abort, { once: true });
      this.#append(entry);
      this.#drain();
    });
  }
  async #drain() {
    if (this.#active) { this.#notify(); return; }
    // Own the drain for the entire FIFO. A task may throw synchronously;
    // recursion from finally used to grow the JS stack for every such task.
    this.#active = true;
    try {
      while (this.#head) {
        const entry = this.#head;
        this.#unlink(entry);
        entry.signal.removeEventListener('abort', entry.abort);
        this.#notify();
        try { entry.signal.throwIfAborted(); entry.resolve(await entry.task()); }
        catch (error) { entry.reject(error); }
      }
    } finally { this.#active = false; this.#notify(); }
  }
}
