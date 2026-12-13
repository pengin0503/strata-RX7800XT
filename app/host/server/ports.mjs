/** Ports the host listens on: a free one for the helpers, and a plain sentence when the main one cannot be taken. */
import net from 'node:net';

/** True when a value is a valid non-privileged TCP port (1024..65535). */
export const validModelPort = value => Number.isInteger(value) && value >= 1024 && value <= 65535;

/** Why a listen failed, in words a person can act on (Windows keeps whole ranges for Hyper-V, WSL and Docker). */
export function listenProblem(error, port, host = '127.0.0.1', platform = process.platform) {
  const code = error?.code;
  if (code === 'EADDRINUSE') return `Port ${port} is already in use. Strata may already be running; close it or the other program, or start Strata with another port (STRATA_PORT).`;
  if (code === 'EACCES' && platform !== 'win32') return `This system does not let Strata use port ${port}. On Linux and macOS, ports below 1024 need administrator rights. Start Strata with another port (STRATA_PORT), for example 8801.`;
  if (code === 'EACCES') return `Windows or a firewall does not let Strata use port ${port}. Hyper-V, WSL and Docker keep ranges of ports for themselves (see "netsh int ipv4 show excludedportrange protocol=tcp"). Start Strata with another port (STRATA_PORT), for example 8801.`;
  if (code === 'EADDRNOTAVAIL') return `${host} is not an address of this computer, so Strata cannot listen on it. Check STRATA_BIND.`;
  return `Strata cannot listen on ${host}:${port} (${error?.message ?? code ?? 'unknown error'}).`;
}

function tryListen(port, host) {
  if (!Number.isInteger(port) || port < 0 || port > 65535) return Promise.resolve(null);
  return new Promise(resolve => {
    const probe = net.createServer();
    let settled = false;
    const timer = setTimeout(() => {
      try { probe.close(); } catch { /* ignore */ }
      finish(null);
    }, 2000);
    timer.unref?.();
    const finish = value => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      probe.removeAllListeners();
      probe.on('error', () => {});
      resolve(value);
    };
    probe.unref();
    probe.on('connection', socket => socket.destroy());
    probe.once('error', () => {
      try { probe.close(); } catch { /* ignore */ }
      finish(null);
    });
    try {
      probe.listen(port, host, () => {
        const addr = probe.address();
        const got = typeof addr === 'object' && addr ? addr.port : null;
        probe.close(() => finish(got));
      });
    } catch {
      try { probe.close(); } catch { /* ignore */ }
      finish(null);
    }
  });
}

/** `preferred` when it can be taken, else the next free port above it (up to `tries` of them), else any free port. Never throws. */
export async function findFreePort(preferred, host = '127.0.0.1', { skip = [], tries = 20 } = {}) {
  const skipSet = new Set(Array.isArray(skip) ? skip : []);
  const maxTries = Number.isFinite(tries) && tries > 0 ? Math.min(Math.floor(tries), 65535) : 0;
  const start = Number.isInteger(preferred) && preferred >= 1 && preferred <= 65535 ? preferred : 0;
  if (start > 0) {
    for (let offset = 0; offset < maxTries; offset++) {
      const port = start + offset;
      if (port > 65535 || skipSet.has(port)) continue;
      const got = await tryListen(port, host);
      if (got) return got;
    }
  }
  for (let attempt = 0; attempt < 5; attempt++) {
    const got = await tryListen(0, host);
    if (got && !skipSet.has(got)) return got;
  }
  return (await tryListen(0, host)) ?? preferred;
}
