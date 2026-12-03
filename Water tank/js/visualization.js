/**
 * Water Tank Visualizer - SVG Rendering & Step-by-Step Overlay Module
 *
 * Strictly handles presentation and DOM/SVG rendering.
 * Receives computed data from WaterTankAlgorithm without duplicating calculation logic.
 */
(function (root) {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';

  /**
   * Creates an SVG element with attributes.
   *
   * @param {string} tag
   * @param {Record<string, string | number>} [attrs]
   * @returns {SVGElement}
   */
  function createSvgEl(tag, attrs) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      const keys = Object.keys(attrs);
      for (let i = 0; i < keys.length; i += 1) {
        const key = keys[i];
        el.setAttribute(key, String(attrs[key]));
      }
    }
    return el;
  }

  /**
   * Computes a clean integer tick step for large Y-axis heights.
   *
   * @param {number} maxVal
   * @param {number} maxTicks
   * @returns {number}
   */
  function computeNiceStep(maxVal, maxTicks) {
    if (maxVal <= maxTicks) {
      return 1;
    }
    const rawStep = maxVal / maxTicks;
    const magnitude = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const normalized = rawStep / magnitude;

    let niceFactor = 1;
    if (normalized <= 1) niceFactor = 1;
    else if (normalized <= 2) niceFactor = 2;
    else if (normalized <= 5) niceFactor = 5;
    else niceFactor = 10;

    return Math.max(1, Math.round(niceFactor * magnitude));
  }

  /**
   * Renders the SVG water tank chart into a container element.
   *
   * @param {Object} params
   * @param {HTMLElement} params.container
   * @param {HTMLElement | null} params.tooltip
   * @param {number[]} params.heights
   * @param {number[]} params.waterPerColumn
   * @param {number} params.maxHeight
   * @param {'combined' | 'water-only'} params.viewMode
   * @param {Object | null} [params.stepState] - Active step state during animation
   */
  function renderWaterTankSvg(params) {
    const {
      container,
      tooltip,
      heights,
      waterPerColumn,
      maxHeight,
      viewMode = 'combined',
      stepState = null,
    } = params;

    container.innerHTML = '';

    if (!heights || heights.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'svg-empty-state';
      empty.textContent = 'Enter a valid array of block heights above and click Calculate to render the tank.';
      container.appendChild(empty);
      return;
    }

    const n = heights.length;
    const containerWidth = Math.max(container.clientWidth - 24, 320);

    // Dimensions & padding
    const padding = { top: 48, right: 24, bottom: 42, left: 48 };
    const unitGridMode = n <= 45 && maxHeight <= 20;
    const yCeiling = unitGridMode ? Math.max(maxHeight + 1, 4) : Math.max(maxHeight, 1);

    // Calculate responsive column width
    const availableChartWidth = Math.max(containerWidth - padding.left - padding.right, 240);
    let colWidth = availableChartWidth / n;
    const minColWidth = n > 120 ? 6 : 22;
    const maxColWidth = 72;
    colWidth = Math.max(minColWidth, Math.min(maxColWidth, colWidth));

    const chartWidth = Math.round(colWidth * n);
    const chartHeight = unitGridMode
      ? Math.max(220, Math.min(360, yCeiling * 36))
      : 320;

    const svgWidth = padding.left + chartWidth + padding.right;
    const svgHeight = padding.top + chartHeight + padding.bottom;
    const unitHeightPx = chartHeight / yCeiling;

    const svg = createSvgEl('svg', {
      viewBox: `0 0 ${svgWidth} ${svgHeight}`,
      width: svgWidth,
      height: svgHeight,
      role: 'img',
      'aria-label': `Water tank visualization with ${n} blocks and maximum height ${maxHeight}`,
    });

    // Background rect for plot area
    svg.appendChild(
      createSvgEl('rect', {
        x: padding.left,
        y: padding.top,
        width: chartWidth,
        height: chartHeight,
        fill: '#ffffff',
        stroke: '#94a3b8',
        'stroke-width': 1.2,
      })
    );

    // Horizontal grid lines & Y-axis labels
    const yGridGroup = createSvgEl('g', { class: 'grid-y' });
    const yStep = unitGridMode ? 1 : computeNiceStep(yCeiling, 8);

    for (let h = 0; h <= yCeiling; h += yStep) {
      const y = padding.top + chartHeight - h * unitHeightPx;
      yGridGroup.appendChild(
        createSvgEl('line', {
          x1: padding.left,
          y1: y,
          x2: padding.left + chartWidth,
          y2: y,
          stroke: h === 0 ? '#64748b' : '#cbd5e1',
          'stroke-width': h === 0 ? 1.4 : 0.9,
        })
      );

      const label = createSvgEl('text', {
        x: padding.left - 10,
        y: y + 4,
        'text-anchor': 'end',
        fill: '#64748b',
        'font-size': 11,
        'font-weight': 500,
      });
      label.textContent = String(h);
      yGridGroup.appendChild(label);
    }
    svg.appendChild(yGridGroup);

    // Vertical grid lines (full grid for small/medium arrays)
    if (n <= 80) {
      const xGridGroup = createSvgEl('g', { class: 'grid-x' });
      for (let i = 0; i <= n; i += 1) {
        const x = padding.left + i * colWidth;
        xGridGroup.appendChild(
          createSvgEl('line', {
            x1: x,
            y1: padding.top,
            x2: x,
            y2: padding.top + chartHeight,
            stroke: '#cbd5e1',
            'stroke-width': 0.8,
          })
        );
      }
      svg.appendChild(xGridGroup);
    }

    // Columns: Blocks + Water
    const columnsGroup = createSvgEl('g', { class: 'columns-layer' });
    const labelsGroup = createSvgEl('g', { class: 'labels-layer' });
    const showBlockBorder = colWidth >= 10;
    const xLabelStep = n <= 25 ? 1 : Math.ceil(n / 20);

    for (let i = 0; i < n; i += 1) {
      const blockH = heights[i];
      const waterH = waterPerColumn[i] || 0;
      const x = padding.left + i * colWidth;

      const isActiveCol = stepState && stepState.activeIndex === i;

      // Active column highlight backdrop
      if (isActiveCol) {
        columnsGroup.appendChild(
          createSvgEl('rect', {
            x,
            y: padding.top,
            width: colWidth,
            height: chartHeight,
            fill: stepState.side === 'left' ? 'rgba(79, 70, 229, 0.08)' : 'rgba(225, 29, 72, 0.08)',
          })
        );
      }

      // Elevation block (hidden in water-only mode)
      if (viewMode !== 'water-only' && blockH > 0) {
        const blockPx = blockH * unitHeightPx;
        const blockY = padding.top + chartHeight - blockPx;

        columnsGroup.appendChild(
          createSvgEl('rect', {
            class: 'block-rect',
            x: showBlockBorder ? x + 0.5 : x,
            y: blockY,
            width: showBlockBorder ? Math.max(colWidth - 1, 1) : colWidth,
            height: blockPx,
            fill: '#FACC15',
            stroke: showBlockBorder ? '#CA8A04' : 'none',
            'stroke-width': showBlockBorder ? 0.9 : 0,
          })
        );
      }

      // Trapped water rectangle stacked above block
      if (waterH > 0) {
        const waterPx = waterH * unitHeightPx;
        const waterTopY = padding.top + chartHeight - (blockH + waterH) * unitHeightPx;

        columnsGroup.appendChild(
          createSvgEl('rect', {
            class: 'water-rect',
            x: showBlockBorder ? x + 0.5 : x,
            y: waterTopY,
            width: showBlockBorder ? Math.max(colWidth - 1, 1) : colWidth,
            height: waterPx,
            fill: '#0EA5E9',
            'fill-opacity': 0.9,
            stroke: showBlockBorder ? '#0284C7' : 'none',
            'stroke-width': showBlockBorder ? 0.9 : 0,
          })
        );

        // Water surface shimmer line
        if (colWidth >= 10) {
          columnsGroup.appendChild(
            createSvgEl('line', {
              x1: x + 1,
              y1: waterTopY + 1,
              x2: x + colWidth - 1,
              y2: waterTopY + 1,
              stroke: '#7DD3FC',
              'stroke-width': 1.5,
            })
          );
        }
      }

      // Unit cell horizontal dividers inside blocks/water for grid clarity (matching PDF)
      if (unitGridMode && colWidth >= 18) {
        const totalUnits = viewMode === 'water-only' ? (waterH > 0 ? blockH + waterH : 0) : blockH + waterH;
        const startUnit = viewMode === 'water-only' ? blockH : 0;
        for (let u = startUnit + 1; u < totalUnits; u += 1) {
          const uy = padding.top + chartHeight - u * unitHeightPx;
          columnsGroup.appendChild(
            createSvgEl('line', {
              x1: x,
              y1: uy,
              x2: x + colWidth,
              y2: uy,
              stroke: 'rgba(15, 23, 42, 0.16)',
              'stroke-width': 0.8,
            })
          );
        }
      }

      // Value labels above/inside columns when wide enough
      if (colWidth >= 24 && n <= 35) {
        const displayTopUnit = blockH + waterH;
        const topLabelY = padding.top + chartHeight - displayTopUnit * unitHeightPx - 6;

        if (waterH > 0) {
          const wLabel = createSvgEl('text', {
            x: x + colWidth / 2,
            y: padding.top + chartHeight - (blockH + waterH / 2) * unitHeightPx + 4,
            'text-anchor': 'middle',
            fill: '#ffffff',
            'font-size': 11,
            'font-weight': 700,
          });
          wLabel.textContent = `+${waterH}`;
          labelsGroup.appendChild(wLabel);
        }

        if (viewMode !== 'water-only' && blockH > 0 && topLabelY > padding.top + 10) {
          const hLabel = createSvgEl('text', {
            x: x + colWidth / 2,
            y: topLabelY,
            'text-anchor': 'middle',
            fill: '#475569',
            'font-size': 10,
            'font-weight': 600,
          });
          hLabel.textContent = String(blockH);
          labelsGroup.appendChild(hLabel);
        }
      }

      // X-axis column index label
      if (i % xLabelStep === 0) {
        const idxLabel = createSvgEl('text', {
          x: x + colWidth / 2,
          y: padding.top + chartHeight + 18,
          'text-anchor': 'middle',
          fill: '#64748b',
          'font-size': 11,
        });
        idxLabel.textContent = String(i);
        labelsGroup.appendChild(idxLabel);
      }

      // Interactive hover overlay per column
      const hitRect = createSvgEl('rect', {
        class: 'col-hover-target',
        x,
        y: padding.top,
        width: colWidth,
        height: chartHeight,
        fill: 'transparent',
        tabindex: n <= 60 ? 0 : -1,
        'aria-label': `Index ${i}: block height ${blockH}, trapped water ${waterH}`,
      });

      if (tooltip) {
        const showTip = (clientX, clientY) => {
          const wrapperRect = container.parentElement.getBoundingClientRect();
          tooltip.innerHTML =
            `<strong>Index ${i}</strong><br/>` +
            `Block Height: ${blockH}<br/>` +
            `Trapped Water: ${waterH} unit${waterH === 1 ? '' : 's'}<br/>` +
            `Total Level: ${blockH + waterH}`;
          tooltip.classList.remove('hidden');

          const tipWidth = tooltip.offsetWidth || 150;
          let leftPos = clientX - wrapperRect.left + 12;
          if (leftPos + tipWidth > wrapperRect.width - 8) {
            leftPos = Math.max(8, clientX - wrapperRect.left - tipWidth - 12);
          }
          const topPos = Math.max(8, clientY - wrapperRect.top - 48);
          tooltip.style.left = `${leftPos}px`;
          tooltip.style.top = `${topPos}px`;
        };

        hitRect.addEventListener('mousemove', (e) => showTip(e.clientX, e.clientY));
        hitRect.addEventListener('mouseenter', (e) => showTip(e.clientX, e.clientY));
        hitRect.addEventListener('mouseleave', () => tooltip.classList.add('hidden'));
      }

      columnsGroup.appendChild(hitRect);
    }

    svg.appendChild(columnsGroup);
    svg.appendChild(labelsGroup);

    // Step-by-step pointer & max level annotations
    if (stepState) {
      const overlayGroup = createSvgEl('g', { class: 'pointer-overlay' });

      // leftMax & rightMax horizontal dashed guides
      if (stepState.leftMax > 0 && stepState.leftMax <= yCeiling) {
        const lmY = padding.top + chartHeight - stepState.leftMax * unitHeightPx;
        overlayGroup.appendChild(
          createSvgEl('line', {
            x1: padding.left,
            y1: lmY,
            x2: padding.left + (stepState.left + 1) * colWidth,
            y2: lmY,
            stroke: '#4F46E5',
            'stroke-width': 2,
            'stroke-dasharray': '5 4',
          })
        );
      }

      if (stepState.rightMax > 0 && stepState.rightMax <= yCeiling) {
        const rmY = padding.top + chartHeight - stepState.rightMax * unitHeightPx;
        overlayGroup.appendChild(
          createSvgEl('line', {
            x1: padding.left + stepState.right * colWidth,
            y1: rmY,
            x2: padding.left + chartWidth,
            y2: rmY,
            stroke: '#E11D48',
            'stroke-width': 2,
            'stroke-dasharray': '5 4',
          })
        );
      }

      // Draw Pointer Badges (L and R)
      const drawPointerBadge = (index, labelText, color) => {
        const cx = padding.left + (index + 0.5) * colWidth;
        const badgeY = 12;

        overlayGroup.appendChild(
          createSvgEl('rect', {
            x: cx - 13,
            y: badgeY,
            width: 26,
            height: 22,
            rx: 6,
            fill: color,
          })
        );

        const txt = createSvgEl('text', {
          x: cx,
          y: badgeY + 15,
          'text-anchor': 'middle',
          fill: '#ffffff',
          'font-size': 11,
          'font-weight': 700,
        });
        txt.textContent = labelText;
        overlayGroup.appendChild(txt);

        // Pointer stem
        overlayGroup.appendChild(
          createSvgEl('line', {
            x1: cx,
            y1: badgeY + 22,
            x2: cx,
            y2: padding.top,
            stroke: color,
            'stroke-width': 2,
          })
        );
      };

      if (stepState.left === stepState.right) {
        drawPointerBadge(stepState.left, 'L=R', '#0F172A');
      } else {
        drawPointerBadge(stepState.left, 'L', '#4F46E5');
        drawPointerBadge(stepState.right, 'R', '#E11D48');
      }

      svg.appendChild(overlayGroup);
    }

    // Axis titles
    const yAxisTitle = createSvgEl('text', {
      x: 14,
      y: padding.top + chartHeight / 2,
      transform: `rotate(-90 14 ${padding.top + chartHeight / 2})`,
      'text-anchor': 'middle',
      fill: '#64748b',
      'font-size': 11,
      'font-weight': 600,
    });
    yAxisTitle.textContent = 'Height (Units)';
    svg.appendChild(yAxisTitle);

    const xAxisTitle = createSvgEl('text', {
      x: padding.left + chartWidth / 2,
      y: svgHeight - 6,
      'text-anchor': 'middle',
      fill: '#64748b',
      'font-size': 11,
      'font-weight': 600,
    });
    xAxisTitle.textContent = 'Block Index';
    svg.appendChild(xAxisTitle);

    container.appendChild(svg);
  }

  root.WaterTankVisualization = {
    renderWaterTankSvg,
  };
})(typeof globalThis !== 'undefined' ? globalThis : window);
