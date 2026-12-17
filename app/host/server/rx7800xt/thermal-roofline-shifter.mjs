/**
 * Thermal-Power-Aware Roofline Phase-Shifter (TPRS)
 * Target: AMD Radeon RX 7800 XT (gfx1101, 212W PPT, T_mem <= 84°C, Junction 100°C warn / 110°C crit)
 *       + Ryzen 7 9700X + Windows 11 25H2 (31 JPY/kWh)
 *
 * Pure Node.js ESM standard APIs only.
 *
 * Proactively shifts Persistent Grouped WMMA Prefill tile (128x64 -> 64x64),
 * trims CurveK speculative draft ceiling K, and throttles Multitask Governor
 * CPU workers (6 -> 4) before GDDR6 T_mem breaches 84°C or Junction hits 100°C,
 * preventing abrupt AMD driver thermal throttling (0 TDR, uninterrupted inference)
 * while maximizing tok/s/W and minimizing JPY/task.
 */

export const T_MEM_CAP_C = 84;
export const T_JUNCTION_WARN_C = 100;
export const T_JUNCTION_CRIT_C = 110;
export const PPT_LIMIT_W = 212;
export const JPY_PER_KWH = 31;

export const DEFAULT_TOKENS_PER_20_TURN_TASK = 20_000;
export const JOULES_PER_KWH = 3_600_000;

export const GEARS = Object.freeze({
  TURBO_PEAK: 'TURBO_PEAK',
  OPTIMAL_EFFICIENCY: 'OPTIMAL_EFFICIENCY',
  THERMAL_GUARD: 'THERMAL_GUARD',
  COOL_RECOVERY: 'COOL_RECOVERY',
});

/** Ordered from highest thermal/power draw (0) to deepest cooling (3). */
export const GEAR_ORDER = Object.freeze([
  GEARS.TURBO_PEAK,
  GEARS.OPTIMAL_EFFICIENCY,
  GEARS.THERMAL_GUARD,
  GEARS.COOL_RECOVERY,
]);

const GEAR_INDEX_BY_NAME = Object.freeze({
  [GEARS.TURBO_PEAK]: 0,
  [GEARS.OPTIMAL_EFFICIENCY]: 1,
  [GEARS.THERMAL_GUARD]: 2,
  [GEARS.COOL_RECOVERY]: 3,
});

const HOLD_REASONS = Object.freeze([
  'turbo_nominal',
  'hold_optimal_efficiency',
  'hold_thermal_guard',
  'hold_cool_recovery',
]);

const DEFAULT_THRESHOLDS = Object.freeze({
  // Downshift (proactive step toward cooler gear)
  enterOptimalTMemC: 74,
  enterOptimalTJunctionC: 88,
  enterOptimalPowerRatio: 0.95, // ~201.4 W on 212 W PPT

  enterGuardTMemC: 80,
  enterGuardTJunctionC: 94,
  predictiveMinTMemC: 76, // Engage slope lookahead only once memory is warm
  predictiveBreachTMemC: 83, // Trigger THERMAL_GUARD if projected T_mem >= 83°C

  enterRecoveryTMemC: T_MEM_CAP_C, // 84°C
  enterRecoveryTJunctionC: T_JUNCTION_WARN_C, // 100°C

  // Upshift (hysteresis recovery thresholds — well below downshift thresholds)
  exitRecoveryTMemC: 78,
  exitRecoveryTJunctionC: 92,

  exitGuardTMemC: 76,
  exitGuardTJunctionC: 89,

  exitOptimalTMemC: 68,
  exitOptimalTJunctionC: 82,
  exitOptimalPowerRatio: 0.87, // ~184.4 W
});

const DEFAULT_THRESHOLD_KEYS = Object.freeze(Object.keys(DEFAULT_THRESHOLDS));

function isFiniteNonNegative(value) {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}

function isFinitePositive(value) {
  return typeof value === 'number' && Number.isFinite(value) && value > 0;
}

/**
 * Computes RDNA 3 roofline power efficiency and electricity cost metrics.
 *
 * Units:
 *   - tokPerWatt = tokPerSec / (gpuPowerW + cpuPowerW)   [tokens / Joule]
 *   - Energy for N tokens (kWh) = (N * totalPowerW) / (3,600,000 * tokPerSec)
 *   - jpyPer1MTokens = (totalPowerW / (3.6 * tokPerSec)) * jpyPerKwh
 *   - jpyPer20TurnTask = jpyPer1MTokens * (tokensPer20TurnTask / 1,000,000)
 *
 * Fails closed (never returns NaN) on invalid or non-positive inputs.
 */
function createInvalidEfficiency(totalPowerW = 0) {
  return {
    valid: false,
    tokPerWatt: 0,
    gpuTokPerWatt: 0,
    totalPowerW,
    jpyPer1MTokens: Infinity,
    jpyPer20TurnTask: Infinity,
    kwhPer1MTokens: Infinity,
  };
}

function computePowerEfficiencyScalar(
  tokPerSec,
  gpuPowerW,
  cpuPowerW,
  jpyPerKwh,
  tokensPer20TurnTask,
  taskTokenScale,
) {
  const totalPowerRaw =
    isFiniteNonNegative(gpuPowerW) && isFiniteNonNegative(cpuPowerW)
      ? gpuPowerW + cpuPowerW
      : NaN;
  const validPower = Number.isFinite(totalPowerRaw) && totalPowerRaw > 0;
  const validRate = isFinitePositive(tokPerSec);
  const validTariff = isFiniteNonNegative(jpyPerKwh);
  const validTaskTokens = isFinitePositive(tokensPer20TurnTask);

  if (!validPower || !validRate || !validTariff || !validTaskTokens) {
    return createInvalidEfficiency(validPower ? totalPowerRaw : 0);
  }

  const totalPowerW = totalPowerRaw;
  const tokPerWatt = tokPerSec / totalPowerW;
  const gpuTokPerWatt = gpuPowerW > 0 ? tokPerSec / gpuPowerW : 0;

  // 1,000,000 / 3,600,000 = 1 / 3.6
  const kwhPer1MTokens = (1_000_000 * totalPowerW) / (JOULES_PER_KWH * tokPerSec);
  const jpyPer1MTokens = kwhPer1MTokens * jpyPerKwh;
  const jpyPer20TurnTask = jpyPer1MTokens * taskTokenScale;

  if (
    !Number.isFinite(tokPerWatt) ||
    !Number.isFinite(gpuTokPerWatt) ||
    !Number.isFinite(kwhPer1MTokens) ||
    !Number.isFinite(jpyPer1MTokens) ||
    !Number.isFinite(jpyPer20TurnTask)
  ) {
    return createInvalidEfficiency(totalPowerW);
  }

  return {
    valid: true,
    tokPerWatt,
    gpuTokPerWatt,
    totalPowerW,
    jpyPer1MTokens,
    jpyPer20TurnTask,
    kwhPer1MTokens,
  };
}

export function computePowerEfficiency(params) {
  if (!params || typeof params !== 'object') {
    return createInvalidEfficiency(0);
  }
  const tokensPer20TurnTask =
    params.tokensPer20TurnTask === undefined
      ? DEFAULT_TOKENS_PER_20_TURN_TASK
      : params.tokensPer20TurnTask;
  return computePowerEfficiencyScalar(
    params.tokPerSec,
    params.gpuPowerW,
    params.cpuPowerW === undefined ? 0 : params.cpuPowerW,
    params.jpyPerKwh === undefined ? JPY_PER_KWH : params.jpyPerKwh,
    tokensPer20TurnTask,
    tokensPer20TurnTask / 1_000_000,
  );
}

/**
 * Resolves telemetry aliases from HWiNFO VSB / ADLX / direct callers.
 */
function normalizeTelemetryInto(sample, out) {
  if (!sample || typeof sample !== 'object') {
    out.valid = false;
    out.reason = 'telemetry_missing_or_not_object';
    return false;
  }

  const tMemC =
    sample.tMemC !== undefined
      ? sample.tMemC
      : sample.T_mem !== undefined
        ? sample.T_mem
        : sample.memTempC !== undefined
          ? sample.memTempC
          : sample.t_mem_c;

  const tJunctionC =
    sample.tJunctionC !== undefined
      ? sample.tJunctionC
      : sample.T_junction !== undefined
        ? sample.T_junction
        : sample.junctionTempC !== undefined
          ? sample.junctionTempC
          : sample.t_junction_c !== undefined
            ? sample.t_junction_c
            : sample.t_junc_c;

  const gpuPowerW =
    sample.gpuPowerW !== undefined
      ? sample.gpuPowerW
      : sample.powerW !== undefined
        ? sample.powerW
        : sample.power_w !== undefined
          ? sample.power_w
          : sample.tbp_watts;
  const cpuPowerW = sample.cpuPowerW === undefined ? 0 : sample.cpuPowerW;
  const tokPerSec =
    sample.tokPerSec !== undefined
      ? sample.tokPerSec
      : sample.tokensPerSec !== undefined
        ? sample.tokensPerSec
        : sample.decodeTokS !== undefined
          ? sample.decodeTokS
          : 0;
  const timestampMs =
    sample.timestampMs === undefined ? null : sample.timestampMs;

  if (!isFiniteNonNegative(tMemC) || tMemC > 200) {
    out.valid = false;
    out.reason = 'invalid_t_mem';
    return false;
  }
  if (!isFiniteNonNegative(tJunctionC) || tJunctionC > 200) {
    out.valid = false;
    out.reason = 'invalid_t_junction';
    return false;
  }
  if (!isFiniteNonNegative(gpuPowerW) || gpuPowerW > 2000) {
    out.valid = false;
    out.reason = 'invalid_gpu_power';
    return false;
  }
  if (!isFiniteNonNegative(cpuPowerW) || cpuPowerW > 2000) {
    out.valid = false;
    out.reason = 'invalid_cpu_power';
    return false;
  }
  if (!isFiniteNonNegative(tokPerSec) || tokPerSec > 1_000_000) {
    out.valid = false;
    out.reason = 'invalid_tok_per_sec';
    return false;
  }
  if (timestampMs !== null && !isFiniteNonNegative(timestampMs)) {
    out.valid = false;
    out.reason = 'invalid_timestamp';
    return false;
  }

  out.valid = true;
  out.reason = '';
  out.tMemC = tMemC;
  out.tJunctionC = tJunctionC;
  out.gpuPowerW = gpuPowerW;
  out.cpuPowerW = cpuPowerW;
  out.tokPerSec = tokPerSec;
  out.timestampMs = timestampMs;
  return true;
}

function buildGearProfile(gear, { baseSpecK, highCpuWorkers, guardedCpuWorkers }) {
  switch (gear) {
    case GEARS.TURBO_PEAK:
      return {
        gear: GEARS.TURBO_PEAK,
        prefillTile: '128x64',
        maxSpecK: baseSpecK,
        cpuWorkers: highCpuWorkers,
        powerCapRatio: 1.0,
      };
    case GEARS.OPTIMAL_EFFICIENCY:
      return {
        gear: GEARS.OPTIMAL_EFFICIENCY,
        prefillTile: '128x64',
        maxSpecK: Math.max(1, baseSpecK - 1),
        cpuWorkers: highCpuWorkers,
        powerCapRatio: 0.88,
      };
    case GEARS.THERMAL_GUARD:
      return {
        gear: GEARS.THERMAL_GUARD,
        prefillTile: '64x64',
        maxSpecK: Math.max(1, baseSpecK - 2),
        cpuWorkers: guardedCpuWorkers,
        powerCapRatio: 0.78,
      };
    case GEARS.COOL_RECOVERY:
    default:
      return {
        gear: GEARS.COOL_RECOVERY,
        prefillTile: '64x64',
        maxSpecK: Math.max(1, baseSpecK - 3),
        cpuWorkers: guardedCpuWorkers,
        powerCapRatio: 0.65,
      };
  }
}

/**
 * Creates a stateful Thermal-Power-Aware Roofline Phase-Shifter (TPRS) controller.
 *
 * @param {object} [options]
 * @param {string} [options.initialGear='TURBO_PEAK']
 * @param {number} [options.baseSpecK=6] - Baseline CurveK draft length ceiling
 * @param {number} [options.highCpuWorkers=6] - Multitask Governor nominal CPU worker count
 * @param {number} [options.guardedCpuWorkers=4] - Multitask Governor thermal-guarded CPU worker count
 * @param {number} [options.pptLimitW=212] - GPU PPT ceiling in Watts
 * @param {number} [options.jpyPerKwh=31] - Electricity tariff in JPY/kWh
 * @param {number} [options.tokensPer20TurnTask=20000] - Token budget per 20-turn task
 * @param {number} [options.cooldownHoldTicks=3] - Consecutive cool ticks required before stepping up 1 gear
 * @param {number} [options.maxHistory=128] - Maximum bounded telemetry/decision history entries
 * @param {number} [options.slopeLookaheadTicks=1.5] - Thermal trend lookahead multiplier for proactive shift
 * @param {object} [options.thresholds] - Optional threshold overrides
 */
const EMPTY_OPTIONS = Object.freeze({});

export function createThermalRooflineShifter(rawOptions) {
  const options = rawOptions && typeof rawOptions === 'object' ? rawOptions : EMPTY_OPTIONS;
  const initialGearIndex =
    typeof options.initialGear === 'string' &&
    Object.hasOwn(GEAR_INDEX_BY_NAME, options.initialGear)
      ? GEAR_INDEX_BY_NAME[options.initialGear]
      : 0;

  const baseSpecK =
    Number.isInteger(options.baseSpecK) && options.baseSpecK >= 2
      ? Math.min(64, options.baseSpecK)
      : 6;

  const highCpuWorkers =
    Number.isInteger(options.highCpuWorkers) && options.highCpuWorkers >= 1
      ? Math.min(128, options.highCpuWorkers)
      : 6;

  const guardedCpuWorkers =
    Number.isInteger(options.guardedCpuWorkers) &&
    options.guardedCpuWorkers >= 1 &&
    options.guardedCpuWorkers <= highCpuWorkers
      ? options.guardedCpuWorkers
      : Math.min(4, highCpuWorkers);

  const pptLimitW = isFinitePositive(options.pptLimitW)
    ? Math.min(2000, options.pptLimitW)
    : PPT_LIMIT_W;

  const jpyPerKwh = isFiniteNonNegative(options.jpyPerKwh)
    ? options.jpyPerKwh
    : JPY_PER_KWH;

  const tokensPer20TurnTask = isFinitePositive(options.tokensPer20TurnTask)
    ? options.tokensPer20TurnTask
    : DEFAULT_TOKENS_PER_20_TURN_TASK;

  const cooldownHoldTicks =
    Number.isInteger(options.cooldownHoldTicks) && options.cooldownHoldTicks >= 1
      ? Math.min(1000, options.cooldownHoldTicks)
      : 3;

  const maxHistory =
    Number.isInteger(options.maxHistory) && options.maxHistory >= 1
      ? Math.min(10000, options.maxHistory)
      : 128;

  const slopeLookaheadTicks = isFiniteNonNegative(options.slopeLookaheadTicks)
    ? Math.min(10, options.slopeLookaheadTicks)
    : 1.5;

  let thresholds = DEFAULT_THRESHOLDS;
  if (options.thresholds && typeof options.thresholds === 'object') {
    const rawThresholds = options.thresholds;
    const customThresholds = { ...DEFAULT_THRESHOLDS };
    for (let i = 0; i < DEFAULT_THRESHOLD_KEYS.length; i += 1) {
      const key = DEFAULT_THRESHOLD_KEYS[i];
      const candidate = rawThresholds[key];
      if (typeof candidate !== 'number' || !Number.isFinite(candidate) || candidate <= 0) continue;
      customThresholds[key] = key.endsWith('PowerRatio')
        ? Math.max(0.05, Math.min(1.0, candidate))
        : Math.max(1, Math.min(150, candidate));
    }
    thresholds = customThresholds;
  }

  const profileOpts = { baseSpecK, highCpuWorkers, guardedCpuWorkers };
  const gearProfiles = GEAR_ORDER.map((gear) => Object.freeze(buildGearProfile(gear, profileOpts)));
  const gearTargetPptW = gearProfiles.map((p) => Number((pptLimitW * p.powerCapRatio).toFixed(1)));
  const enterOptimalPowerW = pptLimitW * thresholds.enterOptimalPowerRatio;
  const exitOptimalPowerW = pptLimitW * thresholds.exitOptimalPowerRatio;
  const taskTokenScale = tokensPer20TurnTask / 1_000_000;
  // Reusable per-instance scratch objects eliminate 2 allocations per update() tick.
  const normScratch = {
    valid: false,
    reason: '',
    tMemC: 0,
    tJunctionC: 0,
    gpuPowerW: 0,
    cpuPowerW: 0,
    tokPerSec: 0,
    timestampMs: null,
  };
  const downshiftScratch = { targetIndex: 0, reason: '' };

  let currentGearIndex = initialGearIndex;
  let cooldownCounter = 0;
  let lastValidTMemC = null;
  let tickCount = 0;
  // O(1) circular ring buffer for bounded history (eliminates O(N) Array.splice shifts per tick)
  const historyRing = new Array(maxHistory);
  let historyHead = 0;
  let historyCount = 0;

  function pushHistory(entry) {
    if (historyCount < maxHistory) {
      let idx = historyHead + historyCount;
      if (idx >= maxHistory) idx -= maxHistory;
      historyRing[idx] = entry;
      historyCount += 1;
    } else {
      historyRing[historyHead] = entry;
      historyHead += 1;
      if (historyHead === maxHistory) historyHead = 0;
    }
  }

  function evaluateDownshiftTargetInto(tMemC, tJunctionC, gpuPowerW, predictedTMemC, out) {
    if (
      tMemC >= thresholds.enterRecoveryTMemC ||
      tJunctionC >= thresholds.enterRecoveryTJunctionC
    ) {
      out.targetIndex = 3; // COOL_RECOVERY
      out.reason =
        tJunctionC >= T_JUNCTION_CRIT_C
          ? 'junction_critical_recovery'
          : tJunctionC >= thresholds.enterRecoveryTJunctionC
            ? 'junction_warn_recovery'
            : 't_mem_cap_recovery';
      return;
    }

    const predictiveGuard =
      tMemC >= thresholds.predictiveMinTMemC &&
      predictedTMemC >= thresholds.predictiveBreachTMemC;

    if (
      tMemC >= thresholds.enterGuardTMemC ||
      tJunctionC >= thresholds.enterGuardTJunctionC ||
      predictiveGuard
    ) {
      out.targetIndex = 2; // THERMAL_GUARD
      out.reason =
        tMemC >= thresholds.enterGuardTMemC || tJunctionC >= thresholds.enterGuardTJunctionC
          ? 'proactive_thermal_guard'
          : 'predictive_slope_thermal_guard';
      return;
    }

    if (
      tMemC >= thresholds.enterOptimalTMemC ||
      tJunctionC >= thresholds.enterOptimalTJunctionC ||
      gpuPowerW >= enterOptimalPowerW
    ) {
      out.targetIndex = 1; // OPTIMAL_EFFICIENCY
      out.reason = 'roofline_optimal_efficiency';
      return;
    }

    out.targetIndex = 0; // TURBO_PEAK
    out.reason = 'thermal_headroom_nominal';
  }

  function canStepUpFrom(gearIndex, tMemC, tJunctionC, gpuPowerW) {
    if (gearIndex === 3) {
      // COOL_RECOVERY -> THERMAL_GUARD
      return (
        tMemC <= thresholds.exitRecoveryTMemC &&
        tJunctionC <= thresholds.exitRecoveryTJunctionC
      );
    }
    if (gearIndex === 2) {
      // THERMAL_GUARD -> OPTIMAL_EFFICIENCY
      return (
        tMemC <= thresholds.exitGuardTMemC &&
        tJunctionC <= thresholds.exitGuardTJunctionC
      );
    }
    if (gearIndex === 1) {
      // OPTIMAL_EFFICIENCY -> TURBO_PEAK
      return (
        tMemC <= thresholds.exitOptimalTMemC &&
        tJunctionC <= thresholds.exitOptimalTJunctionC &&
        gpuPowerW <= exitOptimalPowerW
      );
    }
    return false;
  }

  function makeDecision(
    gearIndex,
    thermalSafe,
    efficiency,
    reason,
    telemetryValid,
    predictedTMemC,
  ) {
    const safeGearIndex = Math.max(0, Math.min(GEAR_ORDER.length - 1, Number.isFinite(gearIndex) ? Math.trunc(gearIndex) : GEAR_ORDER.length - 1));
    const profile = gearProfiles[safeGearIndex];
    return {
      gear: profile.gear,
      prefillTile: profile.prefillTile,
      maxSpecK: profile.maxSpecK,
      cpuWorkers: profile.cpuWorkers,
      powerCapRatio: profile.powerCapRatio,
      thermalSafe,
      efficiency,
      reason,
      telemetryValid,
      predictedTMemC,
      targetPptW: gearTargetPptW[safeGearIndex],
      cooldownHold: {
        heldTicks: cooldownCounter,
        requiredTicks: cooldownHoldTicks,
      },
      processAlive: true,
    };
  }

  function update(rawTelemetry) {
    tickCount += 1;

    // Fail-closed guard: any NaN, Infinity, negative, or malformed telemetry drops immediately to COOL_RECOVERY.
    if (!normalizeTelemetryInto(rawTelemetry, normScratch)) {
      currentGearIndex = 3; // COOL_RECOVERY
      cooldownCounter = 0;
      lastValidTMemC = null;

      const efficiency = createInvalidEfficiency(0);
      const decision = makeDecision(
        currentGearIndex,
        false,
        efficiency,
        `fail_closed_${normScratch.reason}`,
        false,
        null,
      );

      pushHistory({
        tick: tickCount,
        gear: decision.gear,
        tMemC: null,
        tJunctionC: null,
        gpuPowerW: null,
        thermalSafe: false,
        reason: decision.reason,
      });

      return decision;
    }

    const tMemC = normScratch.tMemC;
    const tJunctionC = normScratch.tJunctionC;
    const gpuPowerW = normScratch.gpuPowerW;
    const cpuPowerW = normScratch.cpuPowerW;
    const tokPerSec = normScratch.tokPerSec;

    const deltaTMem = lastValidTMemC === null ? 0 : tMemC - lastValidTMemC;
    const rawPredicted =
      deltaTMem > 0 ? tMemC + deltaTMem * slopeLookaheadTicks : tMemC;
    const predictedTMemC = Number.isFinite(rawPredicted)
      ? Math.max(0, Math.min(200, rawPredicted))
      : tMemC;
    lastValidTMemC = tMemC;

    evaluateDownshiftTargetInto(
      tMemC,
      tJunctionC,
      gpuPowerW,
      predictedTMemC,
      downshiftScratch,
    );
    const targetIndex = downshiftScratch.targetIndex;
    let transitionReason = downshiftScratch.reason;

    if (targetIndex > currentGearIndex) {
      // Need a cooler gear: shift down immediately to prevent thermal breach (0 TDR)
      currentGearIndex = targetIndex;
      cooldownCounter = 0;
    } else if (targetIndex < currentGearIndex) {
      // Candidate for stepping up to a warmer/faster gear: enforce hysteresis + cooldown hold
      if (canStepUpFrom(currentGearIndex, tMemC, tJunctionC, gpuPowerW)) {
        cooldownCounter += 1;
        if (cooldownCounter >= cooldownHoldTicks) {
          // Smooth 1-step-at-a-time upshift
          currentGearIndex -= 1;
          cooldownCounter = 0;
          transitionReason = 'cooldown_step_up';
        } else {
          transitionReason = 'cooldown_hold_pending';
        }
      } else {
        // Inside hysteresis deadband: hold current gear without oscillation
        cooldownCounter = 0;
        transitionReason = 'hysteresis_hold';
      }
    } else {
      // Holding current target gear
      cooldownCounter = 0;
      transitionReason = HOLD_REASONS[currentGearIndex];
    }

    const thermalSafe =
      tMemC <= T_MEM_CAP_C && tJunctionC < T_JUNCTION_WARN_C;

    const efficiency = computePowerEfficiencyScalar(
      tokPerSec,
      gpuPowerW,
      cpuPowerW,
      jpyPerKwh,
      tokensPer20TurnTask,
      taskTokenScale,
    );

    const roundedPredictedTMemC =
      Math.trunc(predictedTMemC) === predictedTMemC
        ? predictedTMemC
        : Math.round(predictedTMemC * 100) / 100;

    const decision = makeDecision(
      currentGearIndex,
      thermalSafe,
      efficiency,
      transitionReason,
      true,
      roundedPredictedTMemC,
    );

    pushHistory({
      tick: tickCount,
      gear: decision.gear,
      tMemC,
      tJunctionC,
      gpuPowerW,
      cpuPowerW,
      tokPerSec,
      tokPerWatt: efficiency.tokPerWatt,
      jpyPer1MTokens: efficiency.jpyPer1MTokens,
      thermalSafe,
      reason: decision.reason,
    });

    return decision;
  }

  function getState() {
    const profile = gearProfiles[currentGearIndex];
    return {
      gear: profile.gear,
      prefillTile: profile.prefillTile,
      maxSpecK: profile.maxSpecK,
      cpuWorkers: profile.cpuWorkers,
      powerCapRatio: profile.powerCapRatio,
      tickCount,
      cooldownHold: {
        heldTicks: cooldownCounter,
        requiredTicks: cooldownHoldTicks,
      },
      historyLength: historyCount,
      maxHistory,
    };
  }

  function getHistory() {
    const out = new Array(historyCount);
    const firstChunk = Math.min(historyCount, maxHistory - historyHead);
    for (let i = 0; i < firstChunk; i += 1) {
      out[i] = historyRing[historyHead + i];
    }
    for (let i = firstChunk; i < historyCount; i += 1) {
      out[i] = historyRing[i - firstChunk];
    }
    return out;
  }

  function reset() {
    currentGearIndex = initialGearIndex;
    cooldownCounter = 0;
    lastValidTMemC = null;
    tickCount = 0;
    historyRing.fill(undefined);
    historyHead = 0;
    historyCount = 0;
  }

  return {
    update,
    getState,
    getHistory,
    reset,
  };
}
