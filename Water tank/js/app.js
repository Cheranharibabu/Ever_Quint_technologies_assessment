/**
 * Water Tank Visualizer - Application Controller
 *
 * Connects DOM events, input validation, metrics dashboard,
 * sample presets, SVG visualization, and step-by-step playback.
 */
(function (root) {
  'use strict';

  const Algo = root.WaterTankAlgorithm;
  const Viz = root.WaterTankVisualization;

  const SAMPLE_EXAMPLES = [
    {
      name: 'Assignment Example',
      input: '[0,4,0,0,0,6,0,6,4,0]',
      expectedLabel: '18 Units',
    },
    {
      name: 'Classic Valley',
      input: '[3,0,2,0,4]',
      expectedLabel: '7 Units',
    },
    {
      name: 'Multi-Pocket',
      input: '[4,2,0,3,2,5]',
      expectedLabel: '9 Units',
    },
    {
      name: 'Symmetric Tank',
      input: '[3,0,3]',
      expectedLabel: '3 Units',
    },
    {
      name: 'Ascending Stairs',
      input: '[1,2,3,4]',
      expectedLabel: '0 Units',
    },
    {
      name: 'Descending Stairs',
      input: '[4,3,2,1]',
      expectedLabel: '0 Units',
    },
    {
      name: 'All Zeros',
      input: '[0,0,0,0]',
      expectedLabel: '0 Units',
    },
  ];

  const state = {
    heights: [],
    totalWater: 0,
    waterPerColumn: [],
    maxHeight: 0,
    viewMode: 'combined',
    steps: [],
    stepIndex: -1,
    isPlaying: false,
    timerId: null,
    speedMs: 700,
    animationSupported: true,
  };

  // DOM References
  const dom = {};

  function cacheDom() {
    dom.form = document.getElementById('tank-form');
    dom.input = document.getElementById('heights-input');
    dom.errorBanner = document.getElementById('input-error');
    dom.loadExampleBtn = document.getElementById('load-example-btn');
    dom.clearBtn = document.getElementById('clear-btn');
    dom.samplesList = document.getElementById('samples-list');

    dom.metricWater = document.getElementById('metric-water');
    dom.metricWaterSub = document.getElementById('metric-water-sub');
    dom.metricBlocks = document.getElementById('metric-blocks');
    dom.metricMaxHeight = document.getElementById('metric-max-height');

    dom.modeCombinedBtn = document.getElementById('mode-combined-btn');
    dom.modeWaterBtn = document.getElementById('mode-water-btn');

    dom.playBtn = document.getElementById('play-btn');
    dom.pauseBtn = document.getElementById('pause-btn');
    dom.stepPrevBtn = document.getElementById('step-prev-btn');
    dom.stepNextBtn = document.getElementById('step-next-btn');
    dom.resetAnimBtn = document.getElementById('reset-anim-btn');
    dom.speedSelect = document.getElementById('speed-select');

    dom.stepCounter = document.getElementById('step-counter');
    dom.runningWater = document.getElementById('running-water');
    dom.readoutLeftMax = document.getElementById('readout-left-max');
    dom.readoutRightMax = document.getElementById('readout-right-max');
    dom.stepExplanation = document.getElementById('step-explanation');

    dom.svgContainer = document.getElementById('svg-container');
    dom.svgTooltip = document.getElementById('svg-tooltip');
  }

  function formatUnits(value) {
    return `${value} Unit${value === 1 ? '' : 's'}`;
  }

  function showError(message) {
    dom.errorBanner.textContent = message;
    dom.errorBanner.classList.remove('hidden');
    dom.input.classList.add('input-invalid');
    dom.input.setAttribute('aria-invalid', 'true');
  }

  function clearError() {
    dom.errorBanner.textContent = '';
    dom.errorBanner.classList.add('hidden');
    dom.input.classList.remove('input-invalid');
    dom.input.removeAttribute('aria-invalid');
  }

  function stopPlaybackTimer() {
    if (state.timerId !== null) {
      clearInterval(state.timerId);
      state.timerId = null;
    }
    state.isPlaying = false;
  }

  function computeRevealedWaterForStep(stepIndex) {
    const revealed = new Array(state.heights.length).fill(0);
    for (let i = 0; i <= stepIndex && i < state.steps.length; i += 1) {
      const s = state.steps[i];
      if (s.waterAdded > 0) {
        revealed[s.activeIndex] = s.waterAdded;
      }
    }
    return revealed;
  }

  function updateDashboard() {
    const blockCount = state.heights.length;
    dom.metricWater.textContent = formatUnits(state.totalWater);
    dom.metricWaterSub.textContent =
      blockCount === 0
        ? 'No blocks loaded'
        : `Across ${blockCount} column${blockCount === 1 ? '' : 's'}`;
    dom.metricBlocks.textContent = String(blockCount);
    dom.metricMaxHeight.textContent = String(state.maxHeight);
  }

  function updatePlaybackControls() {
    const totalSteps = state.steps.length;
    const hasSteps = state.animationSupported && totalSteps > 0;
    const inWalkthrough = hasSteps && state.stepIndex >= 0;

    dom.playBtn.disabled = !hasSteps || state.isPlaying;
    dom.pauseBtn.disabled = !hasSteps || !state.isPlaying;
    dom.stepPrevBtn.disabled = !hasSteps || state.stepIndex <= 0;
    dom.stepNextBtn.disabled = !hasSteps || state.stepIndex >= totalSteps - 1;
    dom.resetAnimBtn.disabled = !hasSteps || state.stepIndex === -1;

    if (!state.animationSupported && state.heights.length > 0) {
      dom.stepCounter.textContent = 'N/A';
      dom.runningWater.textContent = formatUnits(state.totalWater);
      dom.readoutLeftMax.textContent = '-';
      dom.readoutRightMax.textContent = '-';
      dom.stepExplanation.textContent =
        `Step-by-step animation is disabled for arrays larger than ${Algo.DEFAULT_MAX_STEP_ANIMATION_LENGTH} blocks to keep playback readable. Full O(n) calculation and SVG visualization remain active.`;
      return;
    }

    if (!hasSteps) {
      dom.stepCounter.textContent = '0 / 0';
      dom.runningWater.textContent = '0 Units';
      dom.readoutLeftMax.textContent = '0';
      dom.readoutRightMax.textContent = '0';
      dom.stepExplanation.textContent =
        'Enter block heights above to run the Two-Pointer walkthrough.';
      return;
    }

    if (!inWalkthrough) {
      dom.stepCounter.textContent = `0 / ${totalSteps}`;
      dom.runningWater.textContent = '0 Units';
      dom.readoutLeftMax.textContent = '0';
      dom.readoutRightMax.textContent = '0';
      dom.stepExplanation.innerHTML =
        'Click <strong>Play</strong> or <strong>Next</strong> to animate how the two pointers scan inward and calculate trapped water.';
      return;
    }

    const currentStep = state.steps[state.stepIndex];
    dom.stepCounter.textContent = `${currentStep.stepNumber} / ${totalSteps}`;
    dom.runningWater.textContent = formatUnits(currentStep.runningTotal);
    dom.readoutLeftMax.textContent = String(currentStep.leftMax);
    dom.readoutRightMax.textContent = String(currentStep.rightMax);
    dom.stepExplanation.textContent = currentStep.explanation;
  }

  function renderChart() {
    const inWalkthrough =
      state.animationSupported && state.stepIndex >= 0 && state.stepIndex < state.steps.length;

    const activeStep = inWalkthrough ? state.steps[state.stepIndex] : null;
    const displayWater = inWalkthrough
      ? computeRevealedWaterForStep(state.stepIndex)
      : state.waterPerColumn;

    Viz.renderWaterTankSvg({
      container: dom.svgContainer,
      tooltip: dom.svgTooltip,
      heights: state.heights,
      waterPerColumn: displayWater,
      maxHeight: state.maxHeight,
      viewMode: state.viewMode,
      stepState: activeStep,
    });
  }

  function updateSampleChipHighlight(rawValue) {
    const normalized = rawValue.replace(/\s+/g, '');
    const chips = dom.samplesList.querySelectorAll('.sample-chip');
    chips.forEach((chip) => {
      const chipNorm = chip.dataset.input.replace(/\s+/g, '');
      chip.classList.toggle('active', chipNorm === normalized);
    });
  }

  function runCalculation(rawInput) {
    const parsed = Algo.parseAndValidateInput(rawInput);

    if (!parsed.valid) {
      showError(parsed.error);
      return false;
    }

    clearError();
    stopPlaybackTimer();

    const heights = parsed.heights;
    const totalWater = Algo.calculateTrappedWater(heights);
    const distribution = Algo.computeWaterDistribution(heights);

    state.heights = heights;
    state.totalWater = totalWater;
    state.waterPerColumn = distribution.waterPerColumn;
    state.maxHeight = distribution.maxHeight;
    state.stepIndex = -1;

    if (heights.length <= Algo.DEFAULT_MAX_STEP_ANIMATION_LENGTH) {
      state.animationSupported = true;
      state.steps = Algo.generateTwoPointerSteps(heights);
    } else {
      state.animationSupported = false;
      state.steps = [];
    }

    updateSampleChipHighlight(rawInput);
    updateDashboard();
    updatePlaybackControls();
    renderChart();
    return true;
  }

  function startPlayback() {
    if (!state.animationSupported || state.steps.length === 0) {
      return;
    }

    if (state.stepIndex >= state.steps.length - 1) {
      state.stepIndex = -1;
    }

    if (state.stepIndex === -1) {
      state.stepIndex = 0;
      updatePlaybackControls();
      renderChart();
    }

    if (state.stepIndex >= state.steps.length - 1) {
      stopPlaybackTimer();
      updatePlaybackControls();
      return;
    }

    state.isPlaying = true;
    updatePlaybackControls();

    state.timerId = setInterval(() => {
      if (state.stepIndex < state.steps.length - 1) {
        state.stepIndex += 1;
        updatePlaybackControls();
        renderChart();
      }
      if (state.stepIndex >= state.steps.length - 1) {
        stopPlaybackTimer();
        updatePlaybackControls();
      }
    }, state.speedMs);
  }

  function pausePlayback() {
    stopPlaybackTimer();
    updatePlaybackControls();
  }

  function stepNext() {
    if (!state.animationSupported || state.steps.length === 0) {
      return;
    }
    stopPlaybackTimer();
    if (state.stepIndex < state.steps.length - 1) {
      state.stepIndex += 1;
      updatePlaybackControls();
      renderChart();
    }
  }

  function stepPrev() {
    if (!state.animationSupported || state.steps.length === 0) {
      return;
    }
    stopPlaybackTimer();
    if (state.stepIndex > 0) {
      state.stepIndex -= 1;
      updatePlaybackControls();
      renderChart();
    }
  }

  function resetAnimation() {
    stopPlaybackTimer();
    state.stepIndex = -1;
    updatePlaybackControls();
    renderChart();
  }

  function clearAll() {
    stopPlaybackTimer();
    clearError();
    dom.input.value = '';
    state.heights = [];
    state.totalWater = 0;
    state.waterPerColumn = [];
    state.maxHeight = 0;
    state.steps = [];
    state.stepIndex = -1;
    state.animationSupported = true;

    updateSampleChipHighlight('');
    updateDashboard();
    updatePlaybackControls();
    renderChart();
    dom.input.focus();
  }

  function setViewMode(mode) {
    state.viewMode = mode;
    const isCombined = mode === 'combined';

    dom.modeCombinedBtn.classList.toggle('active', isCombined);
    dom.modeCombinedBtn.setAttribute('aria-pressed', String(isCombined));

    dom.modeWaterBtn.classList.toggle('active', !isCombined);
    dom.modeWaterBtn.setAttribute('aria-pressed', String(!isCombined));

    renderChart();
  }

  function renderSampleChips() {
    dom.samplesList.innerHTML = '';

    SAMPLE_EXAMPLES.forEach((sample) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sample-chip';
      btn.dataset.input = sample.input;
      btn.setAttribute('role', 'listitem');
      btn.innerHTML =
        `<span class="sample-chip-name">${sample.name}</span>` +
        `<span class="sample-chip-arr">${sample.input}</span>` +
        `<span class="sample-chip-result">${sample.expectedLabel}</span>`;

      btn.addEventListener('click', () => {
        dom.input.value = sample.input;
        runCalculation(sample.input);
      });

      dom.samplesList.appendChild(btn);
    });
  }

  function bindEvents() {
    dom.form.addEventListener('submit', (e) => {
      e.preventDefault();
      runCalculation(dom.input.value);
    });

    dom.loadExampleBtn.addEventListener('click', () => {
      const assignmentInput = SAMPLE_EXAMPLES[0].input;
      dom.input.value = assignmentInput;
      runCalculation(assignmentInput);
    });

    dom.clearBtn.addEventListener('click', clearAll);

    dom.modeCombinedBtn.addEventListener('click', () => setViewMode('combined'));
    dom.modeWaterBtn.addEventListener('click', () => setViewMode('water-only'));

    dom.playBtn.addEventListener('click', startPlayback);
    dom.pauseBtn.addEventListener('click', pausePlayback);
    dom.stepNextBtn.addEventListener('click', stepNext);
    dom.stepPrevBtn.addEventListener('click', stepPrev);
    dom.resetAnimBtn.addEventListener('click', resetAnimation);

    dom.speedSelect.addEventListener('change', (e) => {
      state.speedMs = Number(e.target.value) || 700;
      if (state.isPlaying) {
        stopPlaybackTimer();
        startPlayback();
      }
    });

    // Re-render SVG responsively on window resize
    let resizeTimer = null;
    window.addEventListener('resize', () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        if (state.heights.length > 0) {
          renderChart();
        }
      }, 120);
    });
  }

  function init() {
    cacheDom();
    renderSampleChips();
    bindEvents();
    runCalculation(dom.input.value);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})(window);
