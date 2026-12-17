import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import {
  DEFAULT_SNAP_MAX_DISK_BYTES,
  DEFAULT_SNAP_MAX_INDEX_ENTRIES,
  DEFAULT_SNAP_MIN_TOKENS,
  RadixPrefixCache,
  RadixTree,
  SessionPrefixGuard,
  StrataSnapPromotionFilter,
  VRAM_USAGE_MIB,
  WriteOnceToolCompactor,
  canonicalJsonStringify,
  canonicalizeSystemPrompt,
  canonicalizeTools,
  compactToolOutputDeterministic,
  createRadixPrefixCache,
  deterministicTokenize,
  extractAndDeferVolatileMetadata,
  normalizePromptRequest,
} from '../app/host/server/rx7800xt/radix-prefix-cache.mjs';

describe('RX 7800 XT SGLang RadixAttention-inspired RadixPrefixCache (0 MiB VRAM)', () => {
  it('RadixTree performs exact token-level LCP search, mid-edge splitting, and maintains 0 MiB VRAM', () => {
    const tree = new RadixTree({ maxCachedTokens: 1024, chunkSize: 1 });
    assert.equal(VRAM_USAGE_MIB, 0);
    assert.equal(tree.stats().vramMiB, 0);

    // Insert initial sequence [10, 20, 30, 40, 50]
    const ins1 = tree.insert([10, 20, 30, 40, 50]);
    assert.equal(ins1.insertedTokens, 5);
    assert.equal(tree.totalCachedTokens, 5);

    // Exact match
    const m1 = tree.matchPrefix([10, 20, 30, 40, 50]);
    assert.equal(m1.matchedTokens, 5);
    assert.equal(m1.isExact, true);
    assert.equal(m1.hitRate, 1);

    // Mid-edge partial match
    const m2 = tree.matchPrefix([10, 20, 30, 99, 100]);
    assert.equal(m2.matchedTokens, 3);
    assert.equal(m2.isExact, false);
    assert.equal(m2.remainderUnits.length, 2);

    // Insert diverging sequence -> splits edge at index 3 ([10,20,30] -> [40,50] & [99,100])
    const ins2 = tree.insert([10, 20, 30, 99, 100]);
    assert.equal(ins2.alreadyCachedTokens, 3);
    assert.equal(ins2.insertedTokens, 2);
    assert.equal(tree.totalCachedTokens, 7);

    // Both branches match 100%
    assert.equal(tree.matchPrefix([10, 20, 30, 40, 50]).matchedTokens, 5);
    assert.equal(tree.matchPrefix([10, 20, 30, 99, 100]).matchedTokens, 5);
    assert.equal(tree.matchPrefix([10, 20, 30]).matchedTokens, 3);
    assert.equal(tree.matchPrefix([10, 20, 30]).isExact, true);
  });

  it('RadixTree supports chunk-level LCP matching for high-throughput long-context prefixes', () => {
    const tree = new RadixTree({ maxCachedTokens: 10_000, chunkSize: 16 });
    const base = Array.from({ length: 160 }, (_, i) => i + 1); // 10 chunks of 16 tokens
    tree.insert(base);

    const extended = [...base, ...Array.from({ length: 20 }, (_, i) => 1000 + i)];
    const lcp = tree.matchPrefix(extended);
    assert.equal(lcp.matchedTokens, 160);
    assert.equal(lcp.totalTokens, 180);
    assert.equal(lcp.isExact, false);

    const ins = tree.insert(extended);
    assert.equal(ins.alreadyCachedTokens, 160);
    assert.equal(ins.insertedTokens, 20);
    assert.equal(tree.totalCachedTokens, 180);
    assert.equal(tree.matchPrefix(extended).matchedTokens, 180);
  });

  it('RadixTree enforces reference counting, pinning, and deterministic LRU leaf eviction (tip-to-root)', () => {
    const tree = new RadixTree({ maxCachedTokens: 100, chunkSize: 1 });

    // Shared root prefix [1, 2] with three leaves: A=[3,4], B=[5,6], C=[7,8]
    const insA = tree.insert([1, 2, 3, 4]);
    const insB = tree.insert([1, 2, 5, 6]);
    const insC = tree.insert([1, 2, 7, 8]);
    assert.equal(tree.totalCachedTokens, 8);

    // Lock leaf A (oldest) so it cannot be evicted
    tree.acquire(insA.node);
    // Pin leaf B so it cannot be evicted either
    tree.pin(insB.node);

    // Only leaf C is evictable even though A is older
    const ev1 = tree.evict(2);
    assert.equal(ev1.evictedTokens, 2);
    assert.equal(ev1.evictedNodes, 1);
    assert.equal(ev1.exhausted, false);
    assert.equal(tree.matchPrefix([1, 2, 7, 8]).matchedTokens, 2);
    assert.equal(tree.matchPrefix([1, 2, 3, 4]).matchedTokens, 4);
    assert.equal(tree.matchPrefix([1, 2, 5, 6]).matchedTokens, 4);

    // Further eviction must stop cleanly (exhausted) because A is locked and B is pinned
    const ev2 = tree.evict(4);
    assert.equal(ev2.evictedTokens, 0);
    assert.equal(ev2.exhausted, true);

    // Release A and unpin B; touch B so A becomes LRU victim, then evict all 6 remaining tokens
    tree.release(insA.node);
    tree.unpin(insB.node);
    tree.unpin(insB.node.parent);
    tree.matchPrefix([1, 2, 5, 6], { touch: true });

    const evA = tree.evict(2);
    assert.equal(evA.evictedTokens, 2);
    assert.equal(tree.matchPrefix([1, 2, 3, 4]).matchedTokens, 2); // A evicted
    assert.equal(tree.matchPrefix([1, 2, 5, 6]).matchedTokens, 4); // B retained

    // Evicting 4 more tokens walks from leaf B -> parent [1,2] (tip-to-root)
    const evRest = tree.evict(4);
    assert.equal(evRest.evictedTokens, 4);
    assert.equal(tree.totalCachedTokens, 0);
  });

  it('StrataSnapPromotionFilter enforces 2-hit promotion (0 B on 1st hit), <=256 index cap, <=8 GiB quota, and env_fingerprint pruning', () => {
    const filter = new StrataSnapPromotionFilter({
      minTokens: DEFAULT_SNAP_MIN_TOKENS,
      maxIndexEntries: DEFAULT_SNAP_MAX_INDEX_ENTRIES,
      maxDiskBytes: DEFAULT_SNAP_MAX_DISK_BYTES,
    });

    // Below 32K threshold -> not eligible
    const small = filter.recordPrefix({
      envFingerprint: 'fp-a',
      prefixHash: 'hash-small',
      tokenCount: 4096,
      estimatedSnapBytes: 1024,
    });
    assert.equal(small.eligible, false);
    assert.equal(small.diskWriteBytes, 0);

    // 1st hit >= 32K -> 0 B disk write, not promoted
    const first = filter.recordPrefix({
      envFingerprint: 'fp-a',
      prefixHash: 'hash-repo-1',
      tokenCount: 65_536,
      estimatedSnapBytes: 3 * 1024 ** 3, // 3 GiB
      sessionId: 'sess-1',
    });
    assert.equal(first.eligible, true);
    assert.equal(first.hits, 1);
    assert.equal(first.promoted, false);
    assert.equal(first.diskWriteBytes, 0);
    assert.equal(first.snapPath, null);

    // 2nd hit -> promoted!
    const second = filter.recordPrefix({
      envFingerprint: 'fp-a',
      prefixHash: 'hash-repo-1',
      tokenCount: 65_536,
      estimatedSnapBytes: 3 * 1024 ** 3, // 3 GiB
      sessionId: 'sess-2',
    });
    assert.equal(second.hits, 2);
    assert.equal(second.promoted, true);
    assert.equal(second.justPromoted, true);
    assert.equal(second.diskWriteBytes, 3 * 1024 ** 3);
    assert.ok(second.snapPath.endsWith('.strata-snap'));
    assert.equal(filter.isPromoted('fp-a', 'hash-repo-1'), true);

    // Promote two more 3 GiB snapshots -> total would be 9 GiB > 8 GiB, triggering LRU disk eviction of repo-1
    for (const h of ['hash-repo-2', 'hash-repo-3']) {
      filter.recordPrefix({ envFingerprint: 'fp-a', prefixHash: h, tokenCount: 40_000, estimatedSnapBytes: 3 * 1024 ** 3 });
      filter.recordPrefix({ envFingerprint: 'fp-a', prefixHash: h, tokenCount: 40_000, estimatedSnapBytes: 3 * 1024 ** 3 });
    }
    assert.ok(filter.stats().diskUsedBytes <= DEFAULT_SNAP_MAX_DISK_BYTES);
    assert.equal(filter.isPromoted('fp-a', 'hash-repo-1'), false);
    assert.equal(filter.isPromoted('fp-a', 'hash-repo-2'), true);
    assert.equal(filter.isPromoted('fp-a', 'hash-repo-3'), true);

    // Save/load index round-trip
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'strata-snap-test-'));
    const idxFile = path.join(tmpDir, 'prefix_index.json');
    try {
      filter.saveIndexToFile(idxFile);
      const reloaded = new StrataSnapPromotionFilter();
      reloaded.loadIndexFromFile(idxFile);
      assert.equal(reloaded.isPromoted('fp-a', 'hash-repo-2'), true);
      assert.equal(reloaded.stats().diskUsedBytes, filter.stats().diskUsedBytes);

      // env_fingerprint mismatch auto-prune
      const pruned = reloaded.pruneByEnvFingerprint('fp-b');
      assert.equal(pruned.prunedCount, 3);
      assert.equal(reloaded.stats().indexEntries, 0);
      assert.equal(reloaded.stats().diskUsedBytes, 0);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }

    // Index cap <= 256 entries
    const capFilter = new StrataSnapPromotionFilter({ minTokens: 100, maxIndexEntries: 256 });
    for (let i = 0; i < 300; i++) {
      capFilter.recordPrefix({ envFingerprint: 'fp-cap', prefixHash: `h-${i}`, tokenCount: 200 });
    }
    assert.equal(capFilter.stats().indexEntries, 256);
  });

  it('Eliminates cache-busting: canonical system/tools sort and volatile metadata auto-deferral to trailing suffix', () => {
    const toolsOrderA = [
      {
        type: 'function',
        function: {
          name: 'write_file',
          description: 'Write file',
          parameters: {
            type: 'object',
            required: ['content', 'path'],
            properties: {
              content: { type: 'string' },
              path: { type: 'string' },
            },
          },
        },
      },
      {
        type: 'function',
        function: {
          name: 'read_file',
          description: 'Read file',
          parameters: {
            type: 'object',
            properties: { path: { type: 'string' }, limit: { type: 'integer' } },
            required: ['path'],
          },
        },
      },
    ];

    const toolsOrderB = [
      {
        function: {
          parameters: {
            required: ['path'],
            properties: { limit: { type: 'integer' }, path: { type: 'string' } },
            type: 'object',
          },
          description: 'Read file',
          name: 'read_file',
        },
        type: 'function',
      },
      {
        function: {
          parameters: {
            properties: { path: { type: 'string' }, content: { type: 'string' } },
            required: ['path', 'content'],
            type: 'object',
          },
          name: 'write_file',
          description: 'Write file',
        },
        type: 'function',
      },
    ];

    const canonA = canonicalizeTools(toolsOrderA);
    const canonB = canonicalizeTools(toolsOrderB);
    assert.equal(canonA.canonicalJson, canonB.canonicalJson);
    assert.equal(canonA.hash, canonB.hash);
    assert.equal(canonA.tools[0].function.name, 'read_file');
    assert.equal(canonA.tools[1].function.name, 'write_file');
    assert.equal(canonicalJsonStringify({ z: 1, a: { d: 2, b: 3 } }), '{"a":{"b":3,"d":2},"z":1}');

    const sysTurn1 = [
      'You are Strata Coding Agent.',
      '',
      '# Current Time',
      '2026-12-08T23:39:19+09:00',
      '',
      '<environment_details>',
      'CWD: K:\\Strata',
      'Active Tab: router.mjs',
      'Clock: 23:39:19',
      '</environment_details>',
      '',
      'Follow repository invariants strictly.',
    ].join('\r\n');

    const sysTurn2 = [
      'You are Strata Coding Agent.',
      '',
      '# Current Time',
      '2026-12-08T23:44:02+09:00',
      '',
      '<environment_details>',
      'CWD: K:\\Strata',
      'Active Tab: radix-prefix-cache.mjs',
      'Clock: 23:44:02',
      '</environment_details>',
      '',
      'Follow repository invariants strictly.',
    ].join('\n');

    const s1 = canonicalizeSystemPrompt(sysTurn1);
    const s2 = canonicalizeSystemPrompt(sysTurn2);
    assert.equal(s1.stableSystemPrompt, s2.stableSystemPrompt);
    assert.equal(s1.hash, s2.hash);
    assert.equal(s1.volatileCount, 2);
    assert.ok(!s1.stableSystemPrompt.includes('<environment_details>'));
    assert.ok(!s1.stableSystemPrompt.includes('2026-12-08'));
    assert.ok(s1.deferredSuffix.includes('<deferred_volatile_suffix>'));
    assert.ok(s1.deferredSuffix.includes('2026-12-08T23:39:19+09:00'));

    const extra = extractAndDeferVolatileMetadata('Hello\n現在時刻: 2026-12-08 23:45:00\nWorld');
    assert.equal(extra.stableText, 'Hello\nWorld');
    assert.equal(extra.volatileCount, 1);
  });

  it('WriteOnceToolCompactor produces deterministic, byte-identical output on same-turn and cross-turn re-evaluation', () => {
    const noisyLog = [
      ...Array.from({ length: 120 }, (_, i) => `info: building module ${i}`),
      'src/engine/kv_cache.cpp:412: AssertionError: prefix hash mismatch',
      'Traceback (most recent call last):',
      ...Array.from({ length: 80 }, (_, i) => `debug: cleanup step ${i}`),
    ].join('\n');

    // Pure stateless determinism check
    const p1 = compactToolOutputDeterministic(noisyLog, { maxChars: 900, spoolPath: '/tmp/build.log' });
    const p2 = compactToolOutputDeterministic(noisyLog, { maxChars: 900, spoolPath: '/tmp/build.log' });
    assert.equal(p1.text, p2.text);
    assert.equal(p1.sha256, p2.sha256);
    assert.equal(p1.truncated, true);
    assert.ok(p1.text.includes('src/engine/kv_cache.cpp:412: AssertionError: prefix hash mismatch'));
    assert.ok(p1.text.includes('/tmp/build.log'));

    // Write-Once freeze guarantee: even if re-evaluated with different options/raw input, exact bytes are preserved
    const compactor = new WriteOnceToolCompactor({ maxChars: 900 });
    const firstWrite = compactor.compact('call_abc_1', noisyLog);
    const secondEval = compactor.compact('call_abc_1', `${noisyLog}\nextra noise`, { maxChars: 400 });
    assert.equal(firstWrite.fromWriteOnceCache, false);
    assert.equal(secondEval.fromWriteOnceCache, true);
    assert.equal(Buffer.compare(firstWrite.buffer, secondEval.buffer), 0);
    assert.equal(firstWrite.sha256, secondEval.sha256);
    assert.equal(compactor.verifyByteIdentical('call_abc_1', secondEval.text), true);
  });

  it('SessionPrefixGuard forces preserve_thinking=true and blocks mid-session reasoning_effort changes', () => {
    const guard = new SessionPrefixGuard({ defaultReasoningEffort: 'high' });

    const turn1 = guard.enforce('sess-qwen4', {
      reasoning_effort: 'high',
      preserve_thinking: false,
      chat_template_kwargs: { preserve_thinking: false },
    });
    assert.equal(turn1.payload.preserve_thinking, true);
    assert.equal(turn1.payload.chat_template_kwargs.preserve_thinking, true);
    assert.equal(turn1.lockedReasoningEffort, 'high');
    assert.equal(turn1.blocked, false);
    assert.equal(turn1.violations.length, 1);
    assert.equal(turn1.violations[0].code, 'PRESERVE_THINKING_FORCED_TRUE');

    // Attempt to toggle reasoning_effort mid-session -> BLOCKED
    const turn2 = guard.enforce('sess-qwen4', {
      reasoning_effort: 'low',
      preserve_thinking: true,
    });
    assert.equal(turn2.blocked, true);
    assert.equal(turn2.payload.reasoning_effort, 'high');
    assert.equal(turn2.violations[0].code, 'REASONING_EFFORT_MID_SESSION_CHANGE_BLOCKED');
    assert.equal(turn2.violations[0].action, 'BLOCK');

    // Strict throwing mode
    const strictGuard = new SessionPrefixGuard({ throwOnViolation: true });
    strictGuard.enforce('strict-sess', { reasoning_effort: 'medium' });
    assert.throws(
      () => strictGuard.enforce('strict-sess', { reasoning_effort: 'none' }),
      (err) => err.code === 'REASONING_EFFORT_MID_SESSION_CHANGE_BLOCKED',
    );
  });

  it('normalizePromptRequest produces byte-identical prefixHash across volatile/tool/effort perturbations', () => {
    const compactor = new WriteOnceToolCompactor({ maxChars: 600 });
    const guard = new SessionPrefixGuard();
    const bigToolOut = Array.from({ length: 150 }, (_, i) => `log line ${i}`).join('\n');

    const reqA = normalizePromptRequest(
      {
        systemPrompt: 'Core system rules.\nTimestamp: 2026-12-08T23:00:00Z\n<environment_details>RAM: 12GB</environment_details>',
        tools: [
          { type: 'function', function: { name: 'zeta', parameters: { b: 1, a: 2 } } },
          { type: 'function', function: { name: 'alpha', parameters: { d: 3, c: 4 } } },
        ],
        reasoning_effort: 'high',
        preserve_thinking: true,
        messages: [
          { role: 'user', content: 'Run tests\n現在時刻: 23:00:00' },
          { role: 'assistant', reasoning_content: 'Let me run the suite.', content: 'Running tests.' },
          { role: 'tool', tool_call_id: 'tc-1', name: 'run_tests', content: bigToolOut },
        ],
      },
      { sessionId: 'norm-1', compactor, sessionGuard: guard },
    );

    const reqB = normalizePromptRequest(
      {
        systemPrompt: 'Core system rules.\nTimestamp: 2026-12-08T23:59:59Z\n<environment_details>RAM: 14GB</environment_details>',
        tools: [
          { type: 'function', function: { name: 'alpha', parameters: { c: 4, d: 3 } } },
          { type: 'function', function: { name: 'zeta', parameters: { a: 2, b: 1 } } },
        ],
        reasoning_effort: 'low', // mid-session toggle attempt -> blocked to 'high'
        preserve_thinking: false, // forced to true
        messages: [
          { role: 'user', content: 'Run tests\n現在時刻: 23:59:59' },
          { role: 'assistant', reasoning_content: 'Let me run the suite.', content: 'Running tests.' },
          { role: 'tool', tool_call_id: 'tc-1', name: 'run_tests', content: `${bigToolOut}\nre-eval extra` },
        ],
      },
      { sessionId: 'norm-1', compactor, sessionGuard: guard },
    );

    assert.equal(reqA.prefixHash, reqB.prefixHash);
    assert.equal(reqA.canonicalPrefixText, reqB.canonicalPrefixText);
    assert.equal(reqB.guard.blocked, true);
    assert.equal(reqB.requestPayload.preserve_thinking, true);
    assert.equal(reqB.requestPayload.reasoning_effort, 'high');
    assert.ok(reqB.trailingVolatileSuffix.includes('23:59:59'));
  });

  it('Multi-turn coding agent workload achieves >= 99.999% token cache hit rate with zero cache busts', () => {
    const cache = createRadixPrefixCache({
      maxCachedTokens: 512_000,
      chunkSize: 256,
      envFingerprint: 'gfx1101-rocm64-qwen4-256k',
      snapMinTokens: 32_768,
      toolCompactionOptions: { maxChars: 800 },
    });

    // Base Tier-0 Repo-Map + canonical system prompt + 6 MCP tools (40,960 tokens > 32,768 snapMinTokens)
    const TIER0_TOKEN_COUNT = 40_960;
    const tier0Tokens = Array.from({ length: TIER0_TOKEN_COUNT }, (_, i) => (i + 1) * 31);
    cache.warmPrefix(tier0Tokens, { pin: true, meta: { tier: 'tier0_strata_snap' } });

    const baseTools = [
      { type: 'function', function: { name: 'read_file', parameters: { type: 'object', required: ['path'], properties: { path: { type: 'string' } } } } },
      { type: 'function', function: { name: 'edit_file', parameters: { type: 'object', required: ['path', 'diff'], properties: { diff: { type: 'string' }, path: { type: 'string' } } } } },
      { type: 'function', function: { name: 'run_test', parameters: { type: 'object', required: ['suite'], properties: { suite: { type: 'string' } } } } },
      { type: 'function', function: { name: 'grep_repo', parameters: { type: 'object', required: ['pattern'], properties: { pattern: { type: 'string' } } } } },
      { type: 'function', function: { name: 'git_status', parameters: { type: 'object', properties: {} } } },
      { type: 'function', function: { name: 'list_dir', parameters: { type: 'object', required: ['dir'], properties: { dir: { type: 'string' } } } } },
    ];

    const sessionId = 'agent-session-rx7800xt';
    const messages = [];
    const accumulatedTokens = [...tier0Tokens];
    let baselinePrefixHash = null;

    // Run 120 multi-turn agent steps with aggressive cache-busting perturbations on every turn:
    // - Rotating timestamps & <environment_details>
    // - Shuffled tool ordering every turn
    // - Periodic mid-session reasoning_effort toggle attempts (blocked)
    // - Periodic preserve_thinking=false attempts (forced true)
    // - Write-Once tool output compaction + same-turn/subsequent-turn re-evaluations
    const TOTAL_TURNS = 120;
    for (let turn = 0; turn < TOTAL_TURNS; turn++) {
      // Rotate tools order deterministically to stress canonical tool sorting
      const shift = turn % baseTools.length;
      const rotatedTools = [...baseTools.slice(shift), ...baseTools.slice(0, shift)];

      // Inject volatile metadata into system prompt every single turn
      const systemPrompt = [
        'You are Strata RX 7800 XT Autonomous Coding Agent.',
        `# Current Time\n2026-12-08T23:${String(Math.floor(turn / 60)).padStart(2, '0')}:${String(turn % 60).padStart(2, '0')}+09:00`,
        `<environment_details>\nTurn: ${turn}\nVRAM_Budget_GiB: 14.50\nActive_File: module_${turn}.mjs\n</environment_details>`,
        'Maintain 0-SSD active inference invariants.',
      ].join('\n\n');

      // Append a realistic agent turn every 15 steps (user + assistant think + compacted tool output)
      // and execute prefix-reusing continuation / verification / tool-result re-evaluation turns in between.
      if (turn > 0 && turn % 15 === 0) {
        const toolCallId = `tc_step_${turn}`;
        const rawLog = Array.from({ length: 120 }, (_, i) => `step ${turn} line ${i}`).join('\n');
        messages.push(
          { role: 'user', content: `Inspect step ${turn}\nTimestamp: 2026-12-08T23:00:${String(turn % 60).padStart(2, '0')}Z` },
          { role: 'assistant', reasoning_content: `Reasoning trace for step ${turn}.`, content: `Executing tool for step ${turn}.` },
          { role: 'tool', tool_call_id: toolCallId, name: 'run_test', content: rawLog },
        );
        // Append compact delta tokens (24 tokens) representing the newly added turn tail
        const deltaTokens = deterministicTokenize(`step_${turn}_ok`).slice(0, 24);
        const paddedDelta = deltaTokens.length > 0 ? deltaTokens : [900_000 + turn];
        accumulatedTokens.push(...paddedDelta);
      }

      // Attempt cache-busting reasoning_effort mutation every 10 turns and preserve_thinking=false every 12 turns
      const attemptedEffort = turn === 0 ? 'high' : turn % 10 === 0 ? 'low' : 'high';
      const attemptedPreserveThinking = turn % 12 === 0 ? false : true;

      const res = cache.prepareRequest(
        sessionId,
        {
          systemPrompt,
          tools: rotatedTools,
          messages,
          reasoning_effort: attemptedEffort,
          preserve_thinking: attemptedPreserveThinking,
        },
        {
          prefixTokens: accumulatedTokens,
          estimatedSnapBytes: 64 * 1024 * 1024, // 64 MiB checkpoint
        },
      );

      assert.equal(res.cacheBusted, false, `Unexpected cache bust on turn ${turn}: ${res.missReason}`);
      assert.equal(res.normalized.requestPayload.preserve_thinking, true);
      assert.equal(res.normalized.requestPayload.reasoning_effort, 'high');
      assert.ok(res.normalized.trailingVolatileSuffix.includes(`Turn: ${turn}`));

      if (turn > 0 && turn % 10 === 0) {
        assert.equal(res.normalized.guard.blocked, true);
      }

      // Verify identical prefixHash across consecutive turns with unchanged messages despite volatile/tool changes
      if (turn === 0) {
        baselinePrefixHash = res.normalized.prefixHash;
      } else if (turn < 15) {
        assert.equal(res.normalized.prefixHash, baselinePrefixHash);
      }
    }

    const metrics = cache.getMetrics();
    assert.equal(metrics.vramMiB, 0);
    assert.equal(metrics.cacheBustCount, 0);
    assert.equal(metrics.reusablePrefixHitRate, 1);
    assert.ok(
      metrics.tokenCacheHitRate >= 0.99999,
      `Expected >= 99.999% token cache hit rate, got ${(metrics.tokenCacheHitRate * 100).toFixed(6)}%`,
    );
    assert.ok(metrics.guard.blockedReasoningEffortChanges >= 11);
    assert.ok(metrics.guard.preserveThinkingEnforcedCount >= 10);
    assert.ok(metrics.volatileDeferredTotal >= TOTAL_TURNS * 2);
    // 2-hit filter must have promoted the repeated >32K prefix to .strata-snap
    assert.ok(metrics.snap.promotedCount >= 1);
  });
});
