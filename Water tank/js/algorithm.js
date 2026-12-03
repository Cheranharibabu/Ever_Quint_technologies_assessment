/**
 * Water Tank Problem (Trapping Rain Water) - Core Algorithm & Validation Module
 *
 * Uses the Two-Pointer technique:
 * - Time Complexity: O(n)
 * - Space Complexity: O(1) extra space for calculateTrappedWater
 *
 * Designed to run both in browser environments (window.WaterTankAlgorithm)
 * and in Node.js (CommonJS module.exports) with zero external dependencies.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.WaterTankAlgorithm = factory();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const DEFAULT_MAX_UI_LENGTH = 2000;
  const DEFAULT_MAX_STEP_ANIMATION_LENGTH = 150;

  /**
   * Validates that an array contains only non-negative safe integers.
   * Runs in O(n) time and O(1) extra space.
   *
   * @param {number[]} heights
   */
  function assertValidHeightsArray(heights) {
    if (!Array.isArray(heights)) {
      throw new TypeError('Input must be an array of non-negative integers.');
    }

    for (let i = 0; i < heights.length; i += 1) {
      const value = heights[i];
      if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
        throw new RangeError(
          `Invalid block height at index ${i}: expected a non-negative integer, received ${String(value)}.`
        );
      }
      if (!Number.isSafeInteger(value)) {
        throw new RangeError(
          `Block height at index ${i} (${value}) exceeds Number.MAX_SAFE_INTEGER.`
        );
      }
    }
  }

  /**
   * Computes total trapped rainwater using the Two-Pointer algorithm.
   *
   * Time Complexity: O(n)
   * Space Complexity: O(1) auxiliary space
   *
   * @param {number[]} heights - Array of non-negative integers representing block heights
   * @returns {number} Total units of water trapped between blocks
   */
  function calculateTrappedWater(heights) {
    assertValidHeightsArray(heights);

    if (heights.length < 3) {
      return 0;
    }

    let left = 0;
    let right = heights.length - 1;
    let leftMax = 0;
    let rightMax = 0;
    let totalWater = 0;

    while (left < right) {
      if (heights[left] <= heights[right]) {
        if (heights[left] >= leftMax) {
          leftMax = heights[left];
        } else {
          totalWater += leftMax - heights[left];
        }
        left += 1;
      } else {
        if (heights[right] >= rightMax) {
          rightMax = heights[right];
        } else {
          totalWater += rightMax - heights[right];
        }
        right -= 1;
      }
    }

    return totalWater;
  }

  /**
   * Computes trapped water for each column using the Two-Pointer approach.
   * Used by the SVG renderer to draw per-column water rectangles accurately.
   *
   * @param {number[]} heights
   * @returns {{ totalWater: number, waterPerColumn: number[], maxHeight: number }}
   */
  function computeWaterDistribution(heights) {
    assertValidHeightsArray(heights);

    const n = heights.length;
    const waterPerColumn = new Array(n).fill(0);

    if (n === 0) {
      return { totalWater: 0, waterPerColumn, maxHeight: 0 };
    }

    let maxHeight = 0;
    for (let i = 0; i < n; i += 1) {
      if (heights[i] > maxHeight) {
        maxHeight = heights[i];
      }
    }

    if (n < 3) {
      return { totalWater: 0, waterPerColumn, maxHeight };
    }

    let left = 0;
    let right = n - 1;
    let leftMax = 0;
    let rightMax = 0;
    let totalWater = 0;

    while (left < right) {
      if (heights[left] <= heights[right]) {
        if (heights[left] >= leftMax) {
          leftMax = heights[left];
        } else {
          const trapped = leftMax - heights[left];
          waterPerColumn[left] = trapped;
          totalWater += trapped;
        }
        left += 1;
      } else {
        if (heights[right] >= rightMax) {
          rightMax = heights[right];
        } else {
          const trapped = rightMax - heights[right];
          waterPerColumn[right] = trapped;
          totalWater += trapped;
        }
        right -= 1;
      }
    }

    return { totalWater, waterPerColumn, maxHeight };
  }

  /**
   * Generates step-by-step trace records for the Two-Pointer visualization.
   * Each step captures pointer positions, running maxima, active index,
   * trapped water added at that column, and a human-readable explanation.
   *
   * @param {number[]} heights
   * @returns {Array<Object>}
   */
  function generateTwoPointerSteps(heights) {
    assertValidHeightsArray(heights);

    const n = heights.length;
    if (n === 0) {
      return [];
    }

    const steps = [];
    let left = 0;
    let right = n - 1;
    let leftMax = 0;
    let rightMax = 0;
    let runningTotal = 0;
    let stepNumber = 1;

    while (left < right) {
      const leftVal = heights[left];
      const rightVal = heights[right];

      if (leftVal <= rightVal) {
        const prevLeftMax = leftMax;
        let waterAdded = 0;
        let actionType = 'update-max';
        let explanation = '';

        if (leftVal >= leftMax) {
          leftMax = leftVal;
          explanation =
            `heights[${left}] (${leftVal}) <= heights[${right}] (${rightVal}). ` +
            `Current height ${leftVal} >= leftMax (${prevLeftMax}), so update leftMax = ${leftMax} (0 water trapped).`;
        } else {
          waterAdded = leftMax - leftVal;
          runningTotal += waterAdded;
          actionType = 'trap-water';
          explanation =
            `heights[${left}] (${leftVal}) <= heights[${right}] (${rightVal}). ` +
            `Water at index ${left} = leftMax (${leftMax}) - height (${leftVal}) = ${waterAdded} unit${waterAdded === 1 ? '' : 's'}.`;
        }

        steps.push({
          stepNumber,
          side: 'left',
          activeIndex: left,
          left,
          right,
          nextLeft: left + 1,
          nextRight: right,
          leftHeight: leftVal,
          rightHeight: rightVal,
          leftMax,
          rightMax,
          waterAdded,
          runningTotal,
          actionType,
          explanation,
        });

        left += 1;
      } else {
        const prevRightMax = rightMax;
        let waterAdded = 0;
        let actionType = 'update-max';
        let explanation = '';

        if (rightVal >= rightMax) {
          rightMax = rightVal;
          explanation =
            `heights[${left}] (${leftVal}) > heights[${right}] (${rightVal}). ` +
            `Current height ${rightVal} >= rightMax (${prevRightMax}), so update rightMax = ${rightMax} (0 water trapped).`;
        } else {
          waterAdded = rightMax - rightVal;
          runningTotal += waterAdded;
          actionType = 'trap-water';
          explanation =
            `heights[${left}] (${leftVal}) > heights[${right}] (${rightVal}). ` +
            `Water at index ${right} = rightMax (${rightMax}) - height (${rightVal}) = ${waterAdded} unit${waterAdded === 1 ? '' : 's'}.`;
        }

        steps.push({
          stepNumber,
          side: 'right',
          activeIndex: right,
          left,
          right,
          nextLeft: left,
          nextRight: right - 1,
          leftHeight: leftVal,
          rightHeight: rightVal,
          leftMax,
          rightMax,
          waterAdded,
          runningTotal,
          actionType,
          explanation,
        });

        right -= 1;
      }

      stepNumber += 1;
    }

    // Final meeting step when left === right (boundary element cannot trap water)
    steps.push({
      stepNumber,
      side: 'done',
      activeIndex: left,
      left,
      right,
      nextLeft: left,
      nextRight: right,
      leftHeight: heights[left],
      rightHeight: heights[right],
      leftMax: Math.max(leftMax, heights[left]),
      rightMax: Math.max(rightMax, heights[right]),
      waterAdded: 0,
      runningTotal,
      actionType: 'complete',
      explanation: `Pointers met at index ${left}. Algorithm complete — Total trapped water = ${runningTotal} unit${runningTotal === 1 ? '' : 's'}.`,
    });

    return steps;
  }

  /**
   * Parses and validates user input string representing an array of non-negative integers.
   * Accepts optional outer brackets: e.g. "[0,4,0,0,0,6,0,6,4,0]" or "0, 4, 0, 0, 0, 6, 0, 6, 4, 0".
   *
   * Rejects:
   * - Empty or whitespace-only input
   * - Unbalanced or nested brackets
   * - Extra commas (leading, trailing, or consecutive)
   * - Negative numbers
   * - Decimal numbers
   * - Non-numeric / invalid characters
   * - Arrays exceeding configured maxLength
   *
   * @param {string} rawInput
   * @param {{ maxLength?: number }} [options]
   * @returns {{ valid: boolean, heights: number[], error: string | null }}
   */
  function parseAndValidateInput(rawInput, options) {
    const maxLength =
      options && typeof options.maxLength === 'number'
        ? options.maxLength
        : DEFAULT_MAX_UI_LENGTH;

    if (typeof rawInput !== 'string') {
      return {
        valid: false,
        heights: [],
        error: 'Input must be a comma-separated list of non-negative integers.',
      };
    }

    let trimmed = rawInput.trim();
    if (trimmed.length === 0) {
      return {
        valid: false,
        heights: [],
        error: 'Input cannot be empty. Enter block heights such as 0, 4, 0, 0, 0, 6, 0, 6, 4, 0.',
      };
    }

    const startsWithBracket = trimmed.startsWith('[');
    const endsWithBracket = trimmed.endsWith(']');

    if (startsWithBracket !== endsWithBracket) {
      return {
        valid: false,
        heights: [],
        error: 'Unmatched bracket detected. Either wrap the entire array in [ ... ] or omit brackets.',
      };
    }

    if (startsWithBracket && endsWithBracket) {
      trimmed = trimmed.slice(1, -1).trim();
      if (trimmed.length === 0) {
        return {
          valid: false,
          heights: [],
          error: 'Array is empty ([]). Please include at least one non-negative integer.',
        };
      }
    }

    if (trimmed.includes('[') || trimmed.includes(']')) {
      return {
        valid: false,
        heights: [],
        error: 'Invalid bracket placement. Enter a single flat list of block heights.',
      };
    }

    const rawTokens = trimmed.split(',');
    const heights = [];

    for (let i = 0; i < rawTokens.length; i += 1) {
      const token = rawTokens[i].trim();

      if (token.length === 0) {
        return {
          valid: false,
          heights: [],
          error: `Extra comma detected near position ${i + 1}. Remove leading, trailing, or consecutive commas.`,
        };
      }

      if (/\s/.test(token)) {
        return {
          valid: false,
          heights: [],
          error: `Missing comma between values in "${token}" at position ${i + 1}.`,
        };
      }

      if (/^-/.test(token)) {
        return {
          valid: false,
          heights: [],
          error: `Negative height "${token}" at position ${i + 1} is not allowed. Block heights must be 0 or greater.`,
        };
      }

      if (token.includes('.')) {
        return {
          valid: false,
          heights: [],
          error: `Decimal value "${token}" at position ${i + 1} is not allowed. Block heights must be whole integers.`,
        };
      }

      if (!/^\d+$/.test(token)) {
        return {
          valid: false,
          heights: [],
          error: `Invalid character in "${token}" at position ${i + 1}. Only non-negative whole integers (0, 1, 2, ...) are allowed.`,
        };
      }

      const parsed = Number(token);
      if (!Number.isSafeInteger(parsed)) {
        return {
          valid: false,
          heights: [],
          error: `Value "${token}" at position ${i + 1} exceeds the maximum safe integer limit.`,
        };
      }

      heights.push(parsed);
    }

    if (heights.length > maxLength) {
      return {
        valid: false,
        heights: [],
        error: `Input contains ${heights.length} blocks, exceeding the UI limit of ${maxLength} blocks.`,
      };
    }

    return {
      valid: true,
      heights,
      error: null,
    };
  }

  return {
    DEFAULT_MAX_UI_LENGTH,
    DEFAULT_MAX_STEP_ANIMATION_LENGTH,
    calculateTrappedWater,
    computeWaterDistribution,
    generateTwoPointerSteps,
    parseAndValidateInput,
  };
});
