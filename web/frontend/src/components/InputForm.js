import { config } from '../config.js';

export function renderInputForm(root, { onSubmit, onExample, onClear }) {
  root.innerHTML = `
    <section class="max-w-4xl mx-auto">
      <div class="text-center space-y-4 mb-8">
        <h1 class="text-3xl md:text-4xl font-semibold tracking-tight">ArXiv CS Paper Classifier</h1>
        <p class="text-slate-300">
          Paste a computer science abstract and get discipline, subfield, and methodology insights in seconds.
        </p>
      </div>

      <form id="classification-form" class="space-y-6 bg-slate-900/60 border border-slate-800 rounded-2xl p-6 shadow-xl backdrop-blur">
        <div class="grid gap-4">
          <label class="block text-left">
            <span class="text-sm font-medium text-slate-300">Paper Title <span class="text-slate-500">(optional)</span></span>
            <input id="paper-title" type="text" placeholder="e.g. Neural Approaches to Program Synthesis" class="mt-2 w-full rounded-lg bg-slate-950/80 border border-slate-800 px-4 py-3 text-slate-100 placeholder:text-slate-500 focus:outline-none focus:ring-2 focus:ring-indigo-500" />
          </label>

          <label class="block">
            <span class="text-sm font-medium text-slate-300">Abstract</span>
            <textarea id="paper-abstract" rows="10" minlength="${config.MIN_ABSTRACT_LENGTH}" maxlength="${config.MAX_ABSTRACT_LENGTH}" required class="mt-2 w-full rounded-lg bg-slate-950/80 border border-slate-800 px-4 py-3 text-slate-100 placeholder:text-slate-500 focus:outline-none focus:ring-2 focus:ring-indigo-500 resize-y"></textarea>
            <p id="char-count" class="mt-1 text-xs text-slate-400 text-right">0 / ${config.MAX_ABSTRACT_LENGTH}</p>
          </label>
        </div>

        <div class="grid gap-6 md:grid-cols-2">
          <label class="flex items-center gap-3">
            <input id="include-methodology" type="checkbox" checked class="h-4 w-4 rounded border-slate-600 bg-slate-800 text-indigo-500 focus:ring-indigo-500" />
            <span class="text-sm text-slate-300">Include methodology classification (requires API key)</span>
          </label>

          <label class="block">
            <div class="flex items-center justify-between text-sm text-slate-300">
              <span>Subfield results to display</span>
              <span id="topk-value" class="font-medium">5</span>
            </div>
            <input id="topk-input" type="range" min="1" max="10" value="5" class="mt-2 w-full" />
          </label>
        </div>

        <div class="flex flex-wrap gap-3 justify-end">
          <button type="button" id="example-btn" class="px-4 py-2 rounded-lg border border-slate-700 text-slate-300 hover:bg-slate-800 transition">Use example</button>
          <button type="button" id="clear-btn" class="px-4 py-2 rounded-lg border border-slate-700 text-slate-300 hover:bg-slate-800 transition">Clear</button>
          <button type="submit" class="px-5 py-2 rounded-lg bg-indigo-500 hover:bg-indigo-400 text-white font-medium transition" id="submit-btn">Classify</button>
        </div>
      </form>
    </section>
  `;

  const form = root.querySelector('#classification-form');
  const titleInput = form.querySelector('#paper-title');
  const abstractInput = form.querySelector('#paper-abstract');
  const includeMethodology = form.querySelector('#include-methodology');
  const topkInput = form.querySelector('#topk-input');
  const topkValue = form.querySelector('#topk-value');
  const submitBtn = form.querySelector('#submit-btn');
  const exampleBtn = form.querySelector('#example-btn');
  const clearBtn = form.querySelector('#clear-btn');
  const charCount = form.querySelector('#char-count');

  topkInput.addEventListener('input', () => {
    topkValue.textContent = topkInput.value;
  });

  abstractInput.addEventListener('input', () => {
    charCount.textContent = `${abstractInput.value.length} / ${config.MAX_ABSTRACT_LENGTH}`;
  });

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    onSubmit({
      title: titleInput.value.trim(),
      abstract: abstractInput.value.trim(),
      includeMethodology: includeMethodology.checked,
      topK: Number(topkInput.value),
    });
  });

  exampleBtn.addEventListener('click', () => {
    if (typeof onExample === 'function') {
      onExample({ titleInput, abstractInput });
    }
  });

  clearBtn.addEventListener('click', () => {
    titleInput.value = '';
    abstractInput.value = '';
    includeMethodology.checked = true;
    topkInput.value = 5;
    topkValue.textContent = '5';
    charCount.textContent = `0 / ${config.MAX_ABSTRACT_LENGTH}`;
    if (typeof onClear === 'function') {
      onClear();
    }
  });

  return {
    setLoading(isLoading) {
      const state = Boolean(isLoading);
      submitBtn.disabled = state;
      submitBtn.textContent = state ? 'Classifying…' : 'Classify';
      [titleInput, abstractInput, includeMethodology, topkInput, exampleBtn, clearBtn].forEach((el) => {
        el.disabled = state;
      });
    },
  };
}
