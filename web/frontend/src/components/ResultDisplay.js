import { confidenceLevel, formatConfidence, levelClasses } from '../utils/formatter.js';

export function renderResults(root, result) {
  if (!result) {
    root.innerHTML = `
      <section class="max-w-4xl mx-auto mt-10 text-center text-slate-400">
        <p class="text-sm">Results will appear here after you submit an abstract.</p>
      </section>
    `;
    return;
  }

  const discipline = renderDiscipline(result.discipline);
  const subfields = renderSubfields(result.subfields);
  const methodology = result.methodology ? renderMethodology(result.methodology) : '';
  const runtime = renderRuntime(result);

  root.innerHTML = `
    <section class="max-w-4xl mx-auto space-y-6 mt-10">
      ${discipline}
      ${subfields}
      ${methodology}
      ${runtime}
    </section>
  `;
}

function renderDiscipline(discipline) {
  const topItems = discipline.top_3
    .map((item) => {
      const level = confidenceLevel(item.confidence);
      return `<li class="flex items-center justify-between text-sm bg-slate-900/70 px-3 py-2 rounded-lg border border-slate-800">
        <span>${item.name}</span>
        <span class="px-2 py-0.5 rounded-md text-xs ${levelClasses(level)}">${formatConfidence(item.confidence)}</span>
      </li>`;
    })
    .join('');

  const level = confidenceLevel(discipline.confidence);

  return `
    <article class="bg-slate-900/60 border border-slate-800 rounded-2xl p-6 shadow-lg">
      <h2 class="text-lg font-semibold text-slate-200 mb-3">Primary Discipline</h2>
      <div class="flex items-center justify-between">
        <div>
          <p class="text-2xl font-semibold text-slate-100">${discipline.prediction}</p>
          <p class="text-sm text-slate-400 mt-1">Highest confidence prediction</p>
        </div>
        <span class="px-3 py-1 rounded-lg text-sm ${levelClasses(level)}">${formatConfidence(discipline.confidence)}</span>
      </div>
      <div class="mt-5">
        <h3 class="text-sm font-medium text-slate-300 mb-2">Top alternatives</h3>
        <ul class="space-y-2">${topItems}</ul>
      </div>
    </article>
  `;
}

function renderSubfields(subfields) {
  const items = subfields
    .map((item) => {
      const level = confidenceLevel(item.confidence);
      const badge = item.above_threshold
        ? '<span class="text-xs text-emerald-400">Above threshold</span>'
        : '<span class="text-xs text-rose-400">Below threshold</span>';
      return `
        <li class="border border-slate-800 rounded-xl p-4 bg-slate-900/50 space-y-2">
          <div class="flex items-center justify-between gap-4">
            <div>
              <p class="font-medium text-slate-100">${item.name.replaceAll('_', ' ')}</p>
              <p class="text-xs text-slate-500">Threshold ${formatConfidence(item.threshold)}</p>
            </div>
            <div class="text-right">
              <span class="px-3 py-1 rounded-lg text-sm ${levelClasses(level)}">${formatConfidence(item.confidence)}</span>
              <div>${badge}</div>
            </div>
          </div>
        </li>
      `;
    })
    .join('');

  return `
    <article class="bg-slate-900/60 border border-slate-800 rounded-2xl p-6 shadow-lg">
      <div class="flex items-center justify-between mb-4">
        <h2 class="text-lg font-semibold text-slate-200">Top Subfields</h2>
      </div>
      <ul class="space-y-3">${items}</ul>
    </article>
  `;
}

function renderMethodology(methodology) {
  const level = confidenceLevel(methodology.confidence / 100);
  const confidenceDisplay = typeof methodology.confidence === 'number' && methodology.confidence <= 1
    ? formatConfidence(methodology.confidence)
    : `${Math.round(methodology.confidence)}%`;

  const steps = Object.entries(methodology.analysis_steps || {})
    .filter(([, value]) => value)
    .map(
      ([key, value]) => `
        <div class="border border-slate-800 rounded-xl p-4 bg-slate-900/50">
          <p class="text-xs uppercase tracking-wide text-slate-500 mb-2">${key.replaceAll('_', ' ')}</p>
          <p class="text-sm text-slate-200 whitespace-pre-wrap">${value}</p>
        </div>
      `,
    )
    .join('');

  return `
    <article class="bg-slate-900/60 border border-slate-800 rounded-2xl p-6 shadow-lg">
      <div class="flex items-center justify-between mb-4">
        <h2 class="text-lg font-semibold text-slate-200">Methodology Insight</h2>
        <span class="px-3 py-1 rounded-lg text-sm ${levelClasses(level)}">${confidenceDisplay}</span>
      </div>
      <p class="text-slate-100 font-medium mb-2">${methodology.category.replaceAll('_', ' ')}</p>
      <p class="text-sm text-slate-300 mb-4">${methodology.justification}</p>
      <div class="grid gap-3">
        ${steps || '<p class="text-sm text-slate-500">No analysis steps available.</p>'}
      </div>
      <p class="text-xs text-slate-500 mt-4">Provider: ${methodology.provider || 'N/A'} • Model: ${methodology.model || 'N/A'}</p>
    </article>
  `;
}

function renderRuntime(result) {
  const items = [
    { label: 'Total', value: result.processing_time },
    { label: 'Discipline', value: result.time_discipline },
    { label: 'Subfield', value: result.time_subfield },
    { label: 'Methodology', value: result.time_methodology },
  ];

  const rows = items
    .filter((item) => Number.isFinite(item.value))
    .map(
      (item) => `
        <div class="flex items-center justify-between text-xs sm:text-sm text-slate-400">
          <dt class="font-medium text-slate-300">${item.label}</dt>
          <dd>${item.value.toFixed(2)}s</dd>
        </div>
      `,
    )
    .join('');

  return `
    <article class="bg-slate-900/40 border border-slate-800 rounded-2xl p-4 shadow-inner">
      <h2 class="text-sm font-semibold text-slate-200 mb-3">Runtime Breakdown</h2>
      <dl class="grid gap-2 sm:grid-cols-2">
        ${rows}
      </dl>
    </article>
  `;
}
