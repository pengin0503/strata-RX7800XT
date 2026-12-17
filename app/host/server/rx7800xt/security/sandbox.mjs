/**
 * Zone-A 4-Layer Local Security Sandbox for pengin0503/Strata (RX 7800 XT Blueprint)
 *
 * Layer 1: Cross-platform (Windows/POSIX) path normalization & structural rejection
 * Layer 2: Immutable denylist enforcement (evaluated even inside workspaceRoot)
 * Layer 3: Strict workspaceRoot boundary confinement (lexical + realpath symlink guard)
 * Layer 4: Command risk classification (GREEN / AMBER / RED) & JSONL audit trail
 */
import fs from 'node:fs';
import path from 'node:path';

export const IMMUTABLE_DENY_PATTERNS = Object.freeze([
  Object.freeze({ id: 'ssh_dir', description: 'SSH directory (.ssh)', match: /(?:^|\/)\.ssh(?:\/|$)/i }),
  Object.freeze({ id: 'dotenv_file', description: 'Environment secret files (.env, .env.*)', match: /(?:^|\/)\.env(?:\.[^/]+)?$/i }),
  Object.freeze({ id: 'ssh_private_key', description: 'SSH private keys', match: /(?:^|\/)id_(?:rsa|ed25519|ecdsa|dsa)(?:\.[^/]+)?$/i }),
  Object.freeze({ id: 'chrome_user_data', description: 'Google Chrome User Data', match: /(?:^|\/)appdata\/local\/google\/chrome\/user data(?:\/|$)/i }),
  Object.freeze({ id: 'firefox_profiles', description: 'Mozilla Firefox Profiles', match: /(?:^|\/)appdata\/roaming\/mozilla\/firefox\/profiles(?:\/|$)/i }),
  Object.freeze({ id: 'linux_chrome_config', description: 'Linux Google Chrome profile', match: /(?:^|\/)\.config\/google-chrome(?:\/|$)/i }),
  Object.freeze({ id: 'linux_chromium_config', description: 'Linux Chromium profile', match: /(?:^|\/)\.config\/chromium(?:\/|$)/i }),
  Object.freeze({ id: 'linux_brave_config', description: 'Linux Brave Browser profile', match: /(?:^|\/)\.config\/bravesoftware(?:\/|$)/i }),
  Object.freeze({ id: 'linux_edge_config', description: 'Linux Microsoft Edge profile', match: /(?:^|\/)\.config\/microsoft-edge(?:\/|$)/i }),
  Object.freeze({ id: 'linux_firefox_profiles', description: 'Linux Mozilla Firefox profiles', match: /(?:^|\/)\.mozilla\/firefox(?:\/|$)/i }),
  Object.freeze({ id: 'windows_credentials', description: 'Credentials store', match: /(?:^|\/)credentials(?:\/|$)/i }),
  Object.freeze({ id: 'windows_system32', description: 'Windows System32', match: /(?:^|\/)windows\/system32(?:\/|$)/i }),
  Object.freeze({ id: 'aws_dir', description: 'AWS credentials (.aws)', match: /(?:^|\/)\.aws(?:\/|$)/i }),
  Object.freeze({ id: 'gnupg_dir', description: 'GnuPG keyring (.gnupg)', match: /(?:^|\/)\.gnupg(?:\/|$)/i }),
  Object.freeze({ id: 'browser_cookies_sqlite', description: 'Browser cookies.sqlite', match: /(?:^|\/)cookies\.sqlite(?:-(?:wal|shm|journal))?$/i }),
  Object.freeze({ id: 'kube_config', description: 'Kubernetes config', match: /(?:^|\/)\.kube\/config$/i }),
  Object.freeze({ id: 'docker_config', description: 'Docker auth config', match: /(?:^|\/)\.docker\/config\.json$/i }),
  Object.freeze({ id: 'posix_shadow', description: 'POSIX /etc/shadow', match: /^\/etc\/shadow$/i }),
]);

const WINDOWS_RESERVED_DEVICE_RE = /^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?$/i;
const UNC_OR_DEVICE_PREFIX_RE = /^(?:\\\\|\/\/)/;
const WIN_DRIVE_ABS_RE = /^([a-zA-Z]):[\\/](.*)$/;
const WIN_DRIVE_REL_RE = /^[a-zA-Z]:(?![\\/])/;

function hasAlternateDataStream(rawPath) {
  return rawPath.replace(/^[a-zA-Z]:/, '').includes(':');
}

function findReservedDeviceSegment(rawPath) {
  const segments = rawPath.split(/[\\/]+/).filter(Boolean);
  for (const seg of segments) {
    if (/^[a-zA-Z]:$/.test(seg)) continue;
    const cleaned = seg.replace(/[. ]+$/, '');
    if (cleaned && WINDOWS_RESERVED_DEVICE_RE.test(cleaned)) return seg;
  }
  return null;
}

function parseRawPath(input) {
  const winMatch = WIN_DRIVE_ABS_RE.exec(input);
  if (winMatch) {
    return { kind: 'win', drive: winMatch[1].toLowerCase(), segments: winMatch[2].split(/[\\/]+/).filter(Boolean) };
  }
  if (input.startsWith('/') || input.startsWith('\\')) {
    return { kind: 'posix', drive: null, segments: input.split(/[\\/]+/).filter(Boolean) };
  }
  return { kind: 'rel', drive: null, segments: input.split(/[\\/]+/).filter(Boolean) };
}

function resolveSegments(baseSegments, extraSegments) {
  const stack = [];
  let escapedAboveRoot = false;
  for (const seg of [...baseSegments, ...extraSegments]) {
    if (!seg || seg === '.') continue;
    if (seg === '..') {
      if (stack.length > 0) stack.pop();
      else escapedAboveRoot = true;
      continue;
    }
    stack.push(seg);
  }
  return { segments: stack, escapedAboveRoot };
}

function formatCanonicalPath(kind, drive, segments) {
  return kind === 'win' ? `${drive}:/${segments.join('/')}` : `/${segments.join('/')}`;
}

function testRegexSafe(re, text) {
  if (re.global || re.sticky) re.lastIndex = 0;
  return re.test(text);
}

function matchDenyEntry(canonicalPath, entry) {
  if (!entry) return null;
  if (entry instanceof RegExp) return testRegexSafe(entry, canonicalPath) ? entry.toString() : null;
  if (typeof entry === 'string') {
    const normEntry = entry.replace(/\\/g, '/').toLowerCase();
    if (!normEntry) return null;
    if (normEntry.includes('*')) {
      try {
        const escaped = normEntry.replace(/[.+?^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '[^/]*');
        return new RegExp(`(?:^|/)${escaped}(?:/|$)`, 'i').test(canonicalPath) ? entry : null;
      } catch {
        return null;
      }
    }
    return canonicalPath.toLowerCase().includes(normEntry) ? entry : null;
  }
  if (typeof entry === 'object' && entry.match instanceof RegExp) {
    return testRegexSafe(entry.match, canonicalPath) ? (entry.id || entry.match.toString()) : null;
  }
  return null;
}

function checkDenylists(canonicalPath, extraDeny) {
  for (const pattern of IMMUTABLE_DENY_PATTERNS) {
    const matched = matchDenyEntry(canonicalPath, pattern);
    if (matched) {
      return { allowed: false, reason: 'immutable_denylist', risk: 'RED', normalizedPath: canonicalPath, matchedPattern: matched };
    }
  }
  if (Array.isArray(extraDeny)) {
    for (const pattern of extraDeny) {
      const matched = matchDenyEntry(canonicalPath, pattern);
      if (matched) {
        return { allowed: false, reason: 'extra_denylist', risk: 'RED', normalizedPath: canonicalPath, matchedPattern: matched };
      }
    }
  }
  return null;
}

function isWithinWorkspace(targetObj, rootObj) {
  if (targetObj.kind !== rootObj.kind) return false;
  if (targetObj.kind === 'win' && targetObj.drive !== rootObj.drive) return false;
  if (targetObj.segments.length < rootObj.segments.length) return false;
  const ci = targetObj.kind === 'win';
  for (let i = 0; i < rootObj.segments.length; i += 1) {
    const a = ci ? targetObj.segments[i].toLowerCase() : targetObj.segments[i];
    const b = ci ? rootObj.segments[i].toLowerCase() : rootObj.segments[i];
    if (a !== b) return false;
  }
  return true;
}

/**
 * Resolve symlinks on disk for the deepest existing ancestor of `candidatePath`
 * (including dangling symlinks) so a symlink inside workspaceRoot cannot escape
 * the workspace boundary or reach an immutable denylisted file.
 */
function resolveRealPathOnDisk(candidatePath, hop = 0) {
  if (hop > 16) return { path: null, symlinkError: true };
  try {
    return { path: fs.realpathSync(candidatePath), symlinkError: false };
  } catch (err) {
    if (err?.code === 'ELOOP') return { path: null, symlinkError: true };
    // Walk up until we find an existing ancestor or a dangling symlink
    const trailing = [];
    let current = candidatePath;
    for (let depth = 0; depth < 64; depth += 1) {
      let lst = null;
      try {
        lst = fs.lstatSync(current);
      } catch { /* does not exist */ }
      if (lst) {
        if (lst.isSymbolicLink()) {
          try {
            const linkTarget = fs.readlinkSync(current);
            const parentReal = fs.realpathSync(path.dirname(current));
            const resolvedLink = path.resolve(parentReal, linkTarget);
            const nextCandidate = trailing.length > 0 ? path.join(resolvedLink, ...trailing.reverse()) : resolvedLink;
            return resolveRealPathOnDisk(nextCandidate, hop + 1);
          } catch {
            return { path: null, symlinkError: true };
          }
        }
        try {
          const realAncestor = fs.realpathSync(current);
          return {
            path: trailing.length > 0 ? path.join(realAncestor, ...trailing.reverse()) : realAncestor,
            symlinkError: false,
          };
        } catch {
          return { path: null, symlinkError: true };
        }
      }
      const parent = path.dirname(current);
      if (parent === current) return { path: null, symlinkError: false };
      trailing.push(path.basename(current));
      current = parent;
    }
    return { path: null, symlinkError: true };
  }
}

export function evaluatePathAccess(targetPath, options = {}) {
  const { workspaceRoot, extraDeny = [], followSymlinks = true } = options && typeof options === 'object' ? options : {};
  if (typeof targetPath !== 'string' || targetPath.trim().length === 0) {
    return { allowed: false, reason: 'invalid_path', risk: 'RED', normalizedPath: null, matchedPattern: null };
  }
  if (typeof workspaceRoot !== 'string' || workspaceRoot.trim().length === 0) {
    return { allowed: false, reason: 'missing_workspace_root', risk: 'RED', normalizedPath: null, matchedPattern: null };
  }
  const trimmedTarget = targetPath.trim();
  const trimmedRoot = workspaceRoot.trim();
  if (trimmedTarget.includes('\0') || trimmedRoot.includes('\0')) {
    return { allowed: false, reason: 'null_byte_denied', risk: 'RED', normalizedPath: null, matchedPattern: null };
  }
  if (UNC_OR_DEVICE_PREFIX_RE.test(trimmedTarget)) {
    return { allowed: false, reason: 'unc_path_denied', risk: 'RED', normalizedPath: null, matchedPattern: 'unc_prefix' };
  }
  if (WIN_DRIVE_REL_RE.test(trimmedTarget) || hasAlternateDataStream(trimmedTarget)) {
    return { allowed: false, reason: 'invalid_windows_path', risk: 'RED', normalizedPath: null, matchedPattern: null };
  }
  const rawReserved = findReservedDeviceSegment(trimmedTarget);
  if (rawReserved) {
    return { allowed: false, reason: 'reserved_device_name', risk: 'RED', normalizedPath: null, matchedPattern: rawReserved };
  }

  const parsedRoot = parseRawPath(trimmedRoot);
  if (parsedRoot.kind === 'rel') {
    return { allowed: false, reason: 'invalid_workspace_root', risk: 'RED', normalizedPath: null, matchedPattern: null };
  }
  const rootObj = { kind: parsedRoot.kind, drive: parsedRoot.drive, segments: resolveSegments([], parsedRoot.segments).segments };

  const parsedTarget = parseRawPath(trimmedTarget);
  const targetObj = parsedTarget.kind === 'rel'
    ? { kind: rootObj.kind, drive: rootObj.drive, segments: resolveSegments(rootObj.segments, parsedTarget.segments).segments }
    : { kind: parsedTarget.kind, drive: parsedTarget.drive, segments: resolveSegments([], parsedTarget.segments).segments };

  const normalizedPath = formatCanonicalPath(targetObj.kind, targetObj.drive, targetObj.segments);
  const normReserved = findReservedDeviceSegment(normalizedPath);
  if (normReserved) {
    return { allowed: false, reason: 'reserved_device_name', risk: 'RED', normalizedPath, matchedPattern: normReserved };
  }

  const denyDecision = checkDenylists(normalizedPath, extraDeny);
  if (denyDecision) return denyDecision;

  if (!isWithinWorkspace(targetObj, rootObj)) {
    return { allowed: false, reason: 'outside_workspace', risk: 'RED', normalizedPath, matchedPattern: null };
  }

  // Layer 3b: If workspaceRoot exists on the local filesystem, verify symlinks cannot escape it.
  if (followSymlinks !== false) {
    let realRootFs = null;
    try {
      realRootFs = fs.realpathSync(trimmedRoot);
    } catch { /* virtual / non-existent root (e.g., cross-platform test path) */ }

    if (realRootFs) {
      const candidateFs = parsedTarget.kind === 'rel'
        ? path.resolve(trimmedRoot, trimmedTarget)
        : path.resolve(trimmedTarget);
      const { path: realTargetFs, symlinkError } = resolveRealPathOnDisk(candidateFs);
      if (symlinkError) {
        return { allowed: false, reason: 'symlink_escape', risk: 'RED', normalizedPath, matchedPattern: null };
      }
      if (realTargetFs) {
        const parsedRealRoot = parseRawPath(realRootFs);
        const parsedRealTarget = parseRawPath(realTargetFs);
        const realRootObj = {
          kind: parsedRealRoot.kind,
          drive: parsedRealRoot.drive,
          segments: resolveSegments([], parsedRealRoot.segments).segments,
        };
        const realTargetObj = {
          kind: parsedRealTarget.kind,
          drive: parsedRealTarget.drive,
          segments: resolveSegments([], parsedRealTarget.segments).segments,
        };
        const realCanonical = formatCanonicalPath(realTargetObj.kind, realTargetObj.drive, realTargetObj.segments);
        const realDeny = checkDenylists(realCanonical, extraDeny);
        if (realDeny) return realDeny;
        if (!isWithinWorkspace(realTargetObj, realRootObj)) {
          return { allowed: false, reason: 'symlink_escape', risk: 'RED', normalizedPath: realCanonical, matchedPattern: null };
        }
      }
    }
  }

  return { allowed: true, reason: 'workspace_allowed', risk: 'GREEN', normalizedPath, matchedPattern: null };
}

const RED_COMMAND_RULES = Object.freeze([
  { id: 'rm_recursive_force', re: /\brm\s+(?:-[a-z]*r[a-z]*f|-[a-z]*f[a-z]*r|--recursive\s+--force|--force\s+--recursive)\b/i },
  { id: 'del_recursive', re: /\b(?:del|erase)\b[^\n;&|]*\/[sqf]\b/i },
  { id: 'rmdir_recursive', re: /\b(?:rmdir|rd)\b[^\n;&|]*\/s\b/i },
  { id: 'disk_format', re: /(?:^|[;&|]\s*)(?:format|diskpart|mkfs(?:\.[a-z0-9]+)?|fdisk|parted)\b/i },
  { id: 'reg_delete', re: /\breg(?:\.exe)?\s+(?:delete|add|import)\b/i },
  { id: 'pipe_to_shell', re: /\b(?:curl|wget|iwr|invoke-webrequest|irm|invoke-restmethod)\b[^\n]*\|\s*(?:sh|bash|zsh|dash|pwsh|powershell|cmd|python3?|node)\b/i },
  { id: 'powershell_iex', re: /\b(?:invoke-expression|iex)\b/i },
  { id: 'powershell_encoded', re: /\b(?:powershell|pwsh)(?:\.exe)?\b[^\n;&|]*\s-(?:e|en|enc|encodedcommand)\b/i },
  { id: 'git_force_push', re: /\bgit\s+push\b[^\n;&|]*(?:\s--force(?:-with-lease)?\b|\s-f\b)/i },
  { id: 'git_hard_reset', re: /\bgit\s+reset\s+--hard\b/i },
  { id: 'system_shutdown', re: /\b(?:shutdown|reboot|poweroff|halt|stop-computer|restart-computer)\b/i },
  { id: 'privilege_escalation', re: /\b(?:sudo|su|runas|doas|icacls\s+[^\n]*\/grant|takeown)\b/i },
  { id: 'remote_exfil_http', re: /\b(?:curl|wget)\b[^\n;&|]*(?:\s(?:-X|--request)\s*(?:POST|PUT|DELETE|PATCH)\b|\s(?:-d|--data(?:-raw|-binary|-urlencode)?|-F|--form|-T|--upload-file)\b)/i },
  { id: 'remote_exfil_ps', re: /\b(?:invoke-webrequest|iwr|invoke-restmethod|irm)\b[^\n;&|]*\s-(?:Method\s+(?:Post|Put|Delete|Patch)|Body|InFile)\b/i },
  { id: 'command_substitution', re: /(?:\$\(|`|[<>]\()/ },
  { id: 'raw_dd_write', re: /\bdd\b[^\n;&|]*\bof=/i },
  { id: 'lolbin_download', re: /\b(?:certutil(?:\.exe)?\s+[^\n;&|]*-urlcache|bitsadmin(?:\.exe)?\s+[^\n;&|]*\/transfer)\b/i },
  { id: 'node_eval_or_preload', re: /\bnode\b[^\n;&|]*\s(?:-e|--eval|-p|--print|-r|--require|--import)(?:=|\s|$)/i },
  { id: 'git_diff_output_write', re: /\bgit\s+diff\b[^\n;&|]*\s--output(?:=|\s|$)/i },
  { id: 'rg_preprocessor_exec', re: /\brg\b[^\n;&|]*\s--(?:pre|pre-glob|hostname-bin)(?:=|\s|$)/i },
]);

const AMBER_COMMAND_RULES = Object.freeze([
  { id: 'git_commit', re: /^git\s+commit(?:\s|$)/i },
  { id: 'git_apply', re: /^git\s+apply(?:\s|$)/i },
  { id: 'git_add', re: /^git\s+add(?:\s|$)/i },
  { id: 'git_checkout_switch', re: /^git\s+(?:checkout|switch|stash|merge|rebase|cherry-pick)(?:\s|$)/i },
  { id: 'npm_build_or_script', re: /^npm\s+(?:run\s+build|build|install|ci|test|run\s+test)(?:\s|$)/i },
  { id: 'cargo_build', re: /^cargo\s+(?:build|check|test|fmt|clippy)(?:\s|$)/i },
  { id: 'workspace_file_write', re: /^(?:mkdir|touch|cp|copy|mv|move)\s+/i },
]);

const GREEN_COMMAND_RULES = Object.freeze([
  { id: 'git_status', re: /^git\s+status(?:\s|$)/i },
  { id: 'git_diff', re: /^git\s+diff(?:\s|$)/i },
  { id: 'git_log_show', re: /^git\s+(?:log|show|rev-parse)(?:\s|$)/i },
  { id: 'ls_dir', re: /^(?:ls|dir)(?:\s|$)/i },
  { id: 'cat_read', re: /^(?:cat|type|head|tail)(?:\s|$)/i },
  { id: 'rg_search', re: /^(?:rg|grep|findstr)(?:\s|$)/i },
  { id: 'python_unittest', re: /^(?:python3?|py)\s+-m\s+unittest(?:\s|$)/i },
  { id: 'node_test', re: /^node\s+--test(?:\s|$)/i },
  { id: 'pwd_whoami', re: /^(?:pwd|echo)(?:\s|$)/i },
]);

const RISK_RANK = Object.freeze({ GREEN: 1, AMBER: 2, RED: 3 });

function splitCommandSegments(command) {
  const segments = [];
  let current = '';
  let inSingle = false;
  let inDouble = false;
  for (let i = 0; i < command.length; i += 1) {
    const ch = command[i];
    const next = command[i + 1];
    if (ch === '\\' && !inSingle && next !== undefined) {
      current += ch + next;
      i += 1;
      continue;
    }
    if (ch === "'" && !inDouble) { inSingle = !inSingle; current += ch; continue; }
    if (ch === '"' && !inSingle) { inDouble = !inDouble; current += ch; continue; }
    if (!inSingle && !inDouble) {
      if ((ch === '&' && next === '&') || (ch === '|' && next === '|')) {
        if (current.trim()) segments.push(current.trim());
        current = '';
        i += 1;
        continue;
      }
      if (ch === ';' || ch === '|') {
        if (current.trim()) segments.push(current.trim());
        current = '';
        continue;
      }
      if (ch === '&' && command[i - 1] !== '>' && next !== '>') {
        if (current.trim()) segments.push(current.trim());
        current = '';
        continue;
      }
    }
    current += ch;
  }
  if (current.trim()) segments.push(current.trim());
  return segments;
}

export function classifyCommandRisk(command) {
  if (typeof command !== 'string' || command.trim().length === 0) {
    return { risk: 'RED', reason: 'invalid_command', matchedRule: null, command: typeof command === 'string' ? command : '' };
  }
  const trimmed = command.trim();
  if (/[\r\n\0]/.test(trimmed)) {
    return { risk: 'RED', reason: 'multiline_or_null_command', matchedRule: 'control_char', command: trimmed };
  }
  for (const rule of RED_COMMAND_RULES) {
    if (rule.re.test(trimmed)) {
      return { risk: 'RED', reason: 'destructive_or_high_risk_command', matchedRule: rule.id, command: trimmed };
    }
  }
  const segments = splitCommandSegments(trimmed);
  if (segments.length === 0) {
    return { risk: 'RED', reason: 'invalid_command', matchedRule: null, command: trimmed };
  }
  let highest = { risk: 'GREEN', reason: 'read_only_command', matchedRule: null };
  for (const seg of segments) {
    let segResult = null;
    const hasOutputRedirect = /(?:>|>>)\s*(?!&\d+(?:\s|$))\S/.test(seg);
    for (const rule of AMBER_COMMAND_RULES) {
      if (rule.re.test(seg)) {
        segResult = { risk: 'AMBER', reason: 'workspace_mutation_command', matchedRule: rule.id };
        break;
      }
    }
    if (!segResult) {
      for (const rule of GREEN_COMMAND_RULES) {
        if (rule.re.test(seg)) {
          segResult = hasOutputRedirect
            ? { risk: 'AMBER', reason: 'output_redirection', matchedRule: `${rule.id}:redirect` }
            : { risk: 'GREEN', reason: 'read_only_command', matchedRule: rule.id };
          break;
        }
      }
    }
    if (!segResult) {
      segResult = { risk: 'RED', reason: 'unclassified_command', matchedRule: 'default_deny' };
    }
    if (RISK_RANK[segResult.risk] > RISK_RANK[highest.risk] || highest.matchedRule === null) highest = segResult;
    if (highest.risk === 'RED') break;
  }
  return { ...highest, command: trimmed };
}

export const DEFAULT_MAX_AUDIT_EVENTS = 1000;

function safeSerializeAuditEntry(entry) {
  try {
    return JSON.stringify(entry);
  } catch {
    return JSON.stringify({
      timestamp: entry.timestamp,
      kind: entry.kind,
      target: String(entry.target ?? ''),
      allowed: Boolean(entry.allowed),
      risk: entry.risk,
      reason: entry.reason,
      serializationFallback: true,
    });
  }
}

export function createSecurityGate(options = {}) {
  const {
    workspaceRoot,
    auditLogPath = null,
    extraDeny = [],
    allowAmber = false,
    maxAuditEvents = DEFAULT_MAX_AUDIT_EVENTS,
  } = options && typeof options === 'object' ? options : {};
  const parsedMaxAudit = Number(maxAuditEvents);
  const safeMaxAuditEvents =
    Number.isFinite(parsedMaxAudit) && parsedMaxAudit >= 1
      ? Math.floor(parsedMaxAudit)
      : DEFAULT_MAX_AUDIT_EVENTS;
  const auditEvents = [];
  const frozenExtraDeny = Object.freeze(Array.isArray(extraDeny) ? [...extraDeny] : []);

  function recordAudit(event) {
    const entry = Object.freeze({ timestamp: new Date().toISOString(), ...event });
    if (auditEvents.length >= safeMaxAuditEvents) {
      auditEvents.splice(0, auditEvents.length - safeMaxAuditEvents + 1);
    }
    auditEvents.push(entry);
    if (typeof auditLogPath === 'string' && auditLogPath.trim().length > 0) {
      try {
        fs.mkdirSync(path.dirname(auditLogPath), { recursive: true });
        fs.appendFileSync(auditLogPath, `${safeSerializeAuditEntry(entry)}\n`, 'utf8');
      } catch { /* fail-safe: audit log I/O failure must not break security decision return */ }
    }
    return entry;
  }

  function checkPath(targetPath, metadata = {}) {
    const decision = evaluatePathAccess(targetPath, { workspaceRoot, extraDeny: frozenExtraDeny });
    recordAudit({ kind: 'path', target: targetPath, allowed: decision.allowed, risk: decision.risk, reason: decision.reason, normalizedPath: decision.normalizedPath, matchedPattern: decision.matchedPattern, metadata });
    return decision;
  }

  function checkCommand(command, metadata = {}) {
    const classification = classifyCommandRisk(command);
    const allowed = classification.risk === 'GREEN' || (classification.risk === 'AMBER' && Boolean(allowAmber));
    const requiresApproval = classification.risk === 'AMBER' && !allowAmber;
    const decision = { allowed, requiresApproval, ...classification };
    recordAudit({ kind: 'command', target: command, allowed: decision.allowed, requiresApproval: decision.requiresApproval, risk: decision.risk, reason: decision.reason, matchedRule: decision.matchedRule, metadata });
    return decision;
  }

  return Object.freeze({
    workspaceRoot,
    auditLogPath,
    checkPath,
    checkCommand,
    getAuditEvents: () => auditEvents.map((e) => ({ ...e })),
  });
}
