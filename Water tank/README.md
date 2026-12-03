# Water Tank Visualizer

An interactive, dependency-free web application for solving and visualizing the **Water Tank Problem (Trapping Rain Water)** using the optimal **Two-Pointer** algorithm in **Vanilla JavaScript, HTML5, CSS3, and SVG**.

Built for the **Ever Quint Interview Assignment**.

---

## Assignment Overview

Given an array of non-negative integers (`n > -1`) representing elevation block heights, compute the total units of water trapped between the blocks and visualize the result as a clean grid-based SVG diagram.

### Required Example

- **Input:** `[0,4,0,0,0,6,0,6,4,0]`
- **Expected Output:** `18 Units`

---

## Features

- **Optimal Two-Pointer Solver (`O(n)` time, `O(1)` extra space):** Separates core algorithmic computation (`js/algorithm.js`) from SVG presentation (`js/visualization.js`) and UI orchestration (`js/app.js`).
- **Dual-Mode SVG Visualization:**
  - **Blocks + Water:** Displays yellow elevation blocks, blue trapped water, unit grid lines, axis height labels, and hover tooltips.
  - **Water Only:** Isolates trapped water units on the grid, matching the output view in the assignment specification.
- **Step-by-Step Pointer Walkthrough:** Play, Pause, Prev, Next, Reset, and speed controls (`0.5x` to `4x`) that animate `L` and `R` pointers, `leftMax` / `rightMax` dashed threshold lines, running water totals, and per-step explanations.
- **Result Dashboard:** Live metrics for Total Water Trapped, Number of Blocks, Maximum Height, Time Complexity (`O(n)`), and Space Complexity (`O(1)`).
- **One-Click Sample Presets:** Quickly test the assignment example, classic valleys, multi-pocket basins, monotonic stairs, and flat/zero cases.
- **Robust Input Validation:** Gracefully handles empty inputs, negative numbers, decimals, extra commas, invalid characters, unmatched brackets, and oversized arrays with clear, accessible error messages.
- **Responsive Design:** Adapts cleanly across desktop, tablet, and mobile viewports.

---

## Technologies Used

- **HTML5** (semantic markup, ARIA live regions and accessible controls)
- **CSS3** (modern SaaS layout, CSS Grid, Flexbox, responsive media queries)
- **Vanilla JavaScript (ES6+)** (zero frameworks, zero runtime dependencies)
- **SVG** (dynamically scaled vector grid, bars, water columns, and pointer overlays)
- **Node.js** (only used for running the zero-dependency automated test suite via built-in `assert`)

---

## Project Structure

```text
water-tank-visualizer/
├── index.html               # Application entry page and layout
├── css/
│   └── style.css            # Responsive SaaS styling and component styles
├── js/
│   ├── algorithm.js         # Two-Pointer solver, step trace generator, and input validator
│   ├── visualization.js     # Dynamic SVG grid, blocks, water, and pointer overlay renderer
│   └── app.js               # UI state management, events, presets, and playback controller
├── tests/
│   └── algorithm.test.js    # Automated Node.js test suite (22 unit & edge-case tests)
├── assets/
│   └── logo.svg             # Custom SVG application icon
├── DEVELOPMENT_STATUS.md    # Phase-by-phase build and verification log
├── package.json             # Project metadata and npm test/start scripts
├── .gitignore               # Git ignore rules
└── README.md                # Project documentation
```

---

## Algorithm Explanation

The application solves Trapping Rain Water using the **Two-Pointer Technique**:

1. Initialize two pointers at opposite ends of the array: `left = 0`, `right = n - 1`, along with `leftMax = 0` and `rightMax = 0`.
2. While `left < right`:
   - Compare `heights[left]` and `heights[right]`.
   - If `heights[left] <= heights[right]`:
     - Because there is guaranteed to be a wall on the right at least as tall as `leftMax`, the water level at `left` depends only on `leftMax`.
     - If `heights[left] >= leftMax`, update `leftMax = heights[left]`.
     - Otherwise, add `leftMax - heights[left]` to `totalWater`.
     - Increment `left`.
   - Else (`heights[left] > heights[right]`):
     - Symmetrically, if `heights[right] >= rightMax`, update `rightMax = heights[right]`.
     - Otherwise, add `rightMax - heights[right]` to `totalWater`.
     - Decrement `right`.

### Complexity Analysis

- **Time Complexity:** `O(n)` — Each index is visited at most once by either `left` or `right`.
- **Space Complexity:** `O(1)` — `calculateTrappedWater()` uses only scalar pointer and accumulator variables. *(Note: `computeWaterDistribution()` and `generateTwoPointerSteps()` allocate `O(n)` data solely to render per-column SVG visuals and step-by-step playback.)*

---

## Example Input & Output

```text
Input:  [0,4,0,0,0,6,0,6,4,0]
Output: 18 Units
```

Column breakdown:
- Index `2`: `4 - 0 = 4` units
- Index `3`: `4 - 0 = 4` units
- Index `4`: `4 - 0 = 4` units
- Index `6`: `6 - 0 = 6` units
- **Total:** `4 + 4 + 4 + 6 = 18 Units`

---

## Installation & Running Locally

No build step or third-party dependencies are required.

### Option 1: Open Directly in a Browser
Open `index.html` in any modern web browser.

### Option 2: Run via Local Static Server
Using Node.js:
```bash
cd water-tank-visualizer
npx serve .
```
Or using Python 3:
```bash
cd water-tank-visualizer
python -m http.server 8080
```
Then open `http://localhost:8080` in your browser.

---

## Running Automated Tests

Execute the test suite using Node.js:

```bash
cd water-tank-visualizer
node tests/algorithm.test.js
```

Or via npm:

```bash
npm test
```

The test suite verifies:
- All standard and assignment test cases (`[0,4,0,0,0,6,0,6,4,0]` = `18`, `[0,0,0,0]` = `0`, `[1,2,3,4]` = `0`, `[4,3,2,1]` = `0`, `[3,0,3]` = `3`, `[3,0,2,0,4]` = `7`, `[4,2,0,3,2,5]` = `9`)
- Empty, single-element, two-element, and large arrays (`100,000` elements)
- Input validation (empty, negative, decimal, extra commas, invalid characters, unmatched brackets, UI size bounds)

---

## Git & GitHub Publishing Instructions

Initialize a Git repository and push to a new GitHub repository:

```bash
cd water-tank-visualizer
git init
git add .
git commit -m "feat: implement Water Tank Visualizer with O(n) two-pointer algorithm and SVG UI"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

Replace `<your-username>` and `<your-repo-name>` with your GitHub account and repository name.

