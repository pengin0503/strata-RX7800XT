import { backendEnvironment } from './rx7800xt/os-runtime-profile.mjs';
import { accessSync, constants, closeSync, existsSync, fstatSync, mkdtempSync, openSync, readSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { inspectGgufSet,assertGgufSetCurrent } from './local-models.mjs';
import { ggufStatIdentity } from './gguf.mjs';

// This profile uses offsets from the matching split pack. Never apply it to
// the unsplit shards or another quantization just because it says Qwen4.
export function isSwiftTrunk({ file, arch, count, quant, bytes, m, version, nativeRoles }) {
  if (arch !== 'qwen4exp' || count !== 1 || quant !== 'IQ3_XXS' || bytes !== 15051128064 ||
      basename(file) !== 'heretic-iq3xxs-trunk40.gguf' || (version!==2 && version!==3)) return false;
  const alignment=m?.['general.alignment']??32;
  if((alignment&(alignment-1))!==0)return false;
  if (m?.['qwen4exp.block_count'] !== 40 || m['qwen4exp.embedding_length'] !== 2048 ||
      m['qwen4exp.expert_count'] !== 256 || m['qwen4exp.expert_used_count'] !== 8) return false;
  // In-place IQ expert packs are three matrices per layer. A label and sparse
  // file length are not enough to route a different layout into the Swift runner.
  for (let layer=0; layer<40; layer++) for(const part of ['gate','up','down']) {
    const t=nativeRoles?.get(`blk.${layer}.ffn_${part}_exps.weight`);
    if (!t || ![16,17,18,21,22,29].includes(t.type) || t.shape.length!==3 ||
        t.shape[0] !== (part==='down'?512:2048) || t.shape[1] !== (part==='down'?2048:512) ||
        t.shape[2]!==256) return false;
  }
  return true;
}

/** Verified Swift profile settings (D2): one source for --max-context, config max_ctx and the UI badge. */
export const SWIFT_DEFAULT_CTX = 32768;
export const SWIFT_SUPPORTED_CTX = Object.freeze([32768, 65536, 131072]);
export const SWIFT_SUPPORTED_KV = 'int8';

export function swiftLaunchContext(opts = {}) {
  const raw = opts?.ctx;
  const ctx = raw === undefined || raw === null || raw === '' ? SWIFT_DEFAULT_CTX :
    typeof raw === 'number' || typeof raw === 'string' ? Number(raw) : NaN;
  if (!SWIFT_SUPPORTED_CTX.includes(ctx)) {
    throw new Error(`Swift のコンテキスト長は ${SWIFT_SUPPORTED_CTX.map(n => `${n / 1024}K`).join(' / ')} のみ対応しています。`);
  }
  const rawKv = opts?.kv;
  const kv = rawKv === undefined || rawKv === null || rawKv === '' ? SWIFT_SUPPORTED_KV : rawKv;
  if (kv !== SWIFT_SUPPORTED_KV) throw new Error('Swift の KV 形式は INT8 のみ対応しています。');
  return { ctx, kv };
}

export function swiftLaunch(root, opts,{model=inspectGgufSet(resolve(opts.modelPath))}={}) {
  const { ctx, kv } = swiftLaunchContext(opts);
  assertGgufSetCurrent(model);
  if (!isSwiftTrunk(model)) throw new Error('Swift 用の Heretic IQ3_XXS trunk40 を選択してください。');
  const dir = dirname(model.file);
  const pack = join(dir, 'pack-heretic-iq3xxs');
  const tokenizer = join(pack, 'tokenizer');
  const ple = join(dirname(dir), 'qwen4-mix-s', 'Qwen4-35B-A3B-PLE-Q8_0.gguf');
  const profile = join(dir, 'expert-profile-swift-heretic.bin');
  const vocab = join(dir, 'draft_vocab_ja_code_95k.bin');
  const preset = opts.preset ?? 'ja';
  const drafts = new Map([['ja', 'dflash2-agent-q4.df2p'], ['code', 'dflash2-q8.df2p'], ['off', '']]);
  if (!drafts.has(preset)) throw new Error('Unknown Swift preset');
  const draft = drafts.get(preset) && join(dir, drafts.get(preset));
  const server = 'terminal/serve/server.py';
  const repo = [process.env.STRATA_DESKTOP_REPO, root, join(homedir(), 'Strata')]
    .find(p => p && existsSync(join(p, server))) || root;
  const exe = join(repo, 'build-linux-gfx1101-q4lite/strata');
  const index = join(pack, 'native_experts.txt');
  const required = [exe, join(repo, server), ple, profile, index, join(pack, 'index.txt'),
    join(pack, 'dense.bin'), join(tokenizer, 'vocab.json'), join(tokenizer, 'merges.txt'), ...(draft ? [draft, vocab] : [])];
  const stamps=new Map();
  const recordArtifact=path=>{
    const stat=statSync(path,{bigint:true,throwIfNoEntry:false});
    if(!stat?.isFile()||stat.size<=0n)return false;
    stamps.set(path,ggufStatIdentity(stat));return true;
  };
  const assertCurrent=()=>{
    assertGgufSetCurrent(model);
    for(const [path,identity] of stamps){
      const st=statSync(path,{bigint:true,throwIfNoEntry:false});
      if(!st?.isFile()||ggufStatIdentity(st)!==identity)throw new Error('Swift launch artifact changed: '+path);
    }
    accessSync(exe,constants.X_OK);
  };
  const missing = required.filter(path=>!recordArtifact(path));
  if (missing.length) throw new Error('Swift の起動に必要なファイルがありません。\n' + missing.join('\n'));
  try { accessSync(exe, constants.X_OK); } catch { throw new Error('Swift バイナリを実行できません。\n' + exe); }
  // Only the bounded first line identifies the trunk. Never read the whole expert table
  // or look for the model name outside the index header.
  const fd = openSync(index, constants.O_RDONLY|constants.O_NONBLOCK);
  try {
    if(ggufStatIdentity(fstatSync(fd,{bigint:true}))!==stamps.get(index))throw new Error('Swift index changed during preparation.');
    const prefix = Buffer.alloc(4096);
    const n = readSync(fd, prefix, 0, prefix.length, 0);
    const head = prefix.subarray(0,n);
    const eol = head.indexOf(10);
    if ((eol < 0 && n === prefix.length) ||
      !head.subarray(0, eol < 0 ? n : eol).toString('utf8').includes('absolute offsets in ' + basename(model.file) + ','))
      throw new Error('選択したモデルと pack が一致しません。\n' + index);
    if(ggufStatIdentity(fstatSync(fd,{bigint:true}))!==stamps.get(index))throw new Error('Swift index changed during preparation.');
  } finally { closeSync(fd); }
  const alias = 'strata-local-swift-heretic';
  // Native IQ requires a multi-row verifier even with no drafter (bench_swift_q4lite).
  const args = ['--pack', pack, '--native', model.file, '--ple-gguf', ple, '--ple-io', 'direct',
    '--expert-profile', profile, '--expert-cache', 'auto', '--expert-cache-per-layer', '--resident-experts',
    '--kv', kv, '--prefill', '8192', '--max-context', String(ctx), '--conversation-spill-mib', '0',
    ...(draft ? ['--draft', 'dflash2', '--draft-model', draft, '--draft-fallback', 'none',
      '--mtp-draft-vocab', vocab, '--draft-tap', 'block-input', '--spec', '6', '--draft-cap', '6',
      '--mtp-max-t', '6', '--draft-conf', '0', '--spec-min-p', '0', '--lookup-chain', '0',
      '--lookup-max-t', '0', '--adapt-every', '0', '--adapt-swaps', '0', '--no-prefill-borrow',
      '--pipeline-windows', '0'] : ['--spec', '5', '--mtp-max-t', '1', '--suffix-draft', '0', '--lookup-max-t', '0'])];
  const env = backendEnvironment(process.env);
  env.STRATA_HC_MTP_COMPACT_Q8 = '1';
  env.STRATA_HC_Q8 = '0';
  env.STRATA_KV_FP8 = '0';
  env.STRATA_HIP_SAFE_CAP_MIB ||= '15872';
  // Proven Stage 2/3 RX 7800 XT (gfx1101) head screening & exact kernel defaults.
  env.STRATA_HEAD_SCREEN_2BIT ||= '1';
  if (draft) env.STRATA_DF2_HEAD_SCREEN_2BIT ||= '1';
  // Auto-wire 28 GB 2-GPU (RTX 3060 sm_86 CUDA PLE & long-ctx DFlash2) when built libraries are present.
  // Never pass CUDA_VISIBLE_DEVICES to a HIP process (masks ROCm devices).
  const cudaPleLib = join(repo, 'build-kfd-native/libstrata_cuda_ple_sm86.so');
  const cudaDf2Lib = join(repo, 'build-kfd-native/libstrata_cuda_dflash2_sm86.so');
  if (recordArtifact(cudaPleLib)) {
    delete env.CUDA_VISIBLE_DEVICES;
    env.STRATA_PLE_CUDA_VRAM ||= '1';
    env.STRATA_PLE_CUDA_RESERVE_MIB ||= '2048';
    env.STRATA_STRICT_ZERO_SSD ||= '1';
  }
  if (draft && ctx >= 65536 && recordArtifact(cudaDf2Lib)) {
    delete env.CUDA_VISIBLE_DEVICES;
    env.STRATA_DFLASH2_CUDA ||= '1';
    env.STRATA_DF2_GEMM_TC ||= '1';
  }
  assertCurrent();
  const temp = mkdtempSync(join(tmpdir(), 'strata-swift-'));
  const cleanup = () => rmSync(temp, { recursive: true, force: true });
  const config = join(temp, 'swift.json');
  try {
    writeFileSync(config, JSON.stringify({ exe, cwd: repo, args, tokenizer, model_name: alias,
      arch: 'qwen4exp_q4_lite', max_ctx: ctx }));
  } catch (err) { cleanup(); throw err; }
  return { cleanup, assertCurrent, env, args: [join(repo, server), '--engine', 'strata', '--config', config, '--offline',
    '--host', '127.0.0.1', '--port', '8091', '--parallel', '1', '--no-api-key', '--strict-model'],
    config: { backend: 'swift', alias, port: 8091, ctx, modelPath: model.file, preset, dflash2: !!draft } };
}
