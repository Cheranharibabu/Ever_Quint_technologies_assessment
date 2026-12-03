/**
 * Automated Test Suite for Water Tank Visualizer Algorithm & Validation
 * Run with: node tests/algorithm.test.js
 */
'use strict';

const assert = require('assert');
const {
  calculateTrappedWater,
  computeWaterDistribution,
  generateTwoPointerSteps,
  parseAndValidateInput,
} = require('../js/algorithm.js');

let passed = 0;
let failed = 0;

function test(name, fn) {
  try {
    fn();
    passed += 1;
    console.log(`  [PASS] ${name}`);
  } catch (err) {
    failed += 1;
    console.error(`  [FAIL] ${name}`);
    console.error(`         ${err.message}`);
  }
}

console.log('\nRunning Water Tank Algorithm & Validation Tests...\n');

// 1. Required assignment and standard cases
const coreCases = [
  { input: [0, 4, 0, 0, 0, 6, 0, 6, 4, 0], expected: 18, label: 'Assignment required example' },
  { input: [0, 0, 0, 0], expected: 0, label: 'All zeros' },
  { input: [1, 2, 3, 4], expected: 0, label: 'Strictly ascending' },
  { input: [4, 3, 2, 1], expected: 0, label: 'Strictly descending' },
  { input: [3, 0, 3], expected: 3, label: 'Simple symmetric tank' },
  { input: [3, 0, 2, 0, 4], expected: 7, label: 'Classic uneven tank' },
  { input: [4, 2, 0, 3, 2, 5], expected: 9, label: 'Multi-pocket basin' },
];

coreCases.forEach(({ input, expected, label }) => {
  test(`${label}: [${input.join(',')}] => ${expected}`, () => {
    const result = calculateTrappedWater(input);
    assert.strictEqual(result, expected);

    const dist = computeWaterDistribution(input);
    assert.strictEqual(dist.totalWater, expected);
    const colSum = dist.waterPerColumn.reduce((acc, v) => acc + v, 0);
    assert.strictEqual(colSum, expected);

    const steps = generateTwoPointerSteps(input);
    assert.ok(steps.length > 0, 'Expected non-empty step trace');
    assert.strictEqual(steps[steps.length - 1].runningTotal, expected);
  });
});

// 2. Boundary & edge array cases
test('Empty array [] => 0', () => {
  assert.strictEqual(calculateTrappedWater([]), 0);
  const dist = computeWaterDistribution([]);
  assert.strictEqual(dist.totalWater, 0);
  assert.deepStrictEqual(dist.waterPerColumn, []);
  assert.strictEqual(dist.maxHeight, 0);
  assert.deepStrictEqual(generateTwoPointerSteps([]), []);
});

test('Single element [5] => 0 and [0] => 0', () => {
  assert.strictEqual(calculateTrappedWater([5]), 0);
  assert.strictEqual(calculateTrappedWater([0]), 0);
  assert.strictEqual(generateTwoPointerSteps([5]).length, 1);
  assert.strictEqual(generateTwoPointerSteps([5])[0].runningTotal, 0);
});

test('Two elements [5, 10] => 0 and [10, 5] => 0', () => {
  assert.strictEqual(calculateTrappedWater([5, 10]), 0);
  assert.strictEqual(calculateTrappedWater([10, 5]), 0);
});

test('Flat plateau [5, 5, 5, 5] => 0', () => {
  assert.strictEqual(calculateTrappedWater([5, 5, 5, 5]), 0);
});

test('Zero-bounded deep valley [0, 5, 0, 0, 5, 0] => 10', () => {
  assert.strictEqual(calculateTrappedWater([0, 5, 0, 0, 5, 0]), 10);
});

// 3. Large input arrays & performance (O(n) verification)
test('Large valley array (100,000 elements) computes accurately and quickly', () => {
  const n = 100000;
  const large = new Array(n).fill(0);
  large[0] = 50;
  large[n - 1] = 50;
  const expected = (n - 2) * 50;

  const start = Date.now();
  const actual = calculateTrappedWater(large);
  const elapsedMs = Date.now() - start;

  assert.strictEqual(actual, expected);
  assert.ok(elapsedMs < 500, `Expected < 500ms, took ${elapsedMs}ms`);
});

test('Large alternating array (50,001 elements) computes accurately', () => {
  const n = 50001;
  const alt = new Array(n);
  for (let i = 0; i < n; i += 1) {
    alt[i] = i % 2 === 0 ? 10 : 0;
  }
  // 25,000 zero slots each trapping 10 units => 250,000
  assert.strictEqual(calculateTrappedWater(alt), 250000);
});

// 4. Direct invalid argument checks on algorithm functions
test('calculateTrappedWater rejects non-array, negative, and decimal inputs', () => {
  assert.throws(() => calculateTrappedWater(null), TypeError);
  assert.throws(() => calculateTrappedWater([1, -2, 3]), RangeError);
  assert.throws(() => calculateTrappedWater([1, 2.5, 3]), RangeError);
});

// 5. Input parsing & validation tests
test('parseAndValidateInput accepts valid bracketed and unbracketed inputs', () => {
  const res1 = parseAndValidateInput('[0,4,0,0,0,6,0,6,4,0]');
  assert.strictEqual(res1.valid, true);
  assert.deepStrictEqual(res1.heights, [0, 4, 0, 0, 0, 6, 0, 6, 4, 0]);

  const res2 = parseAndValidateInput(' 3 , 0 , 2 , 0 , 4 ');
  assert.strictEqual(res2.valid, true);
  assert.deepStrictEqual(res2.heights, [3, 0, 2, 0, 4]);

  const res3 = parseAndValidateInput('7');
  assert.strictEqual(res3.valid, true);
  assert.deepStrictEqual(res3.heights, [7]);
});

test('parseAndValidateInput rejects empty and whitespace-only inputs', () => {
  assert.strictEqual(parseAndValidateInput('').valid, false);
  assert.strictEqual(parseAndValidateInput('   ').valid, false);
  assert.strictEqual(parseAndValidateInput('[]').valid, false);
});

test('parseAndValidateInput rejects negative values', () => {
  const res = parseAndValidateInput('[0, -4, 2]');
  assert.strictEqual(res.valid, false);
  assert.match(res.error, /negative/i);
});

test('parseAndValidateInput rejects decimal values', () => {
  const res = parseAndValidateInput('1, 2.5, 3');
  assert.strictEqual(res.valid, false);
  assert.match(res.error, /decimal/i);
});

test('parseAndValidateInput rejects invalid characters and missing commas', () => {
  assert.strictEqual(parseAndValidateInput('1, a, 3').valid, false);
  assert.strictEqual(parseAndValidateInput('1;2;3').valid, false);
  assert.strictEqual(parseAndValidateInput('1 2 3').valid, false);
  assert.strictEqual(parseAndValidateInput('[1, 2').valid, false);
  assert.strictEqual(parseAndValidateInput('[[1, 2]]').valid, false);
});

test('parseAndValidateInput rejects extra commas', () => {
  const consecutive = parseAndValidateInput('1,,2');
  assert.strictEqual(consecutive.valid, false);
  assert.match(consecutive.error, /comma/i);

  const leading = parseAndValidateInput(',1,2');
  assert.strictEqual(leading.valid, false);
  assert.match(leading.error, /comma/i);

  const trailing = parseAndValidateInput('1,2,');
  assert.strictEqual(trailing.valid, false);
  assert.match(trailing.error, /comma/i);
});

test('parseAndValidateInput enforces maxLength guard for UI safety', () => {
  const oversized = new Array(2001).fill('1').join(',');
  const res = parseAndValidateInput(oversized);
  assert.strictEqual(res.valid, false);
  assert.match(res.error, /exceeding/i);
});

console.log(`\nTest Summary: ${passed} passed, ${failed} failed (Total: ${passed + failed})\n`);
if (failed > 0) {
  process.exit(1);
}
