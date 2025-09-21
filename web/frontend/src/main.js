import './styles/main.css';
import { renderInputForm } from './components/InputForm.js';
import { renderResults } from './components/ResultDisplay.js';
import { renderLoading } from './components/LoadingSpinner.js';
import { classifyPaper } from './api.js';
import { config } from './config.js';

const SAMPLE_PAPER = {
  title: 'Contrastive Pretraining for Graph Neural Networks',
  abstract:
    'Graph neural networks (GNNs) have achieved state-of-the-art performance across numerous relational learning tasks. ' +
    'We introduce a contrastive pretraining strategy that aligns node-level and graph-level representations under heavy structural corruption. ' +
    'Extensive experiments on benchmark datasets show consistent improvements over supervised baselines while requiring no task-specific labels. ' +
    'We provide ablation studies, stability analysis, and release pre-trained weights to facilitate future research.',
};

const app = document.getElementById('app');
app.innerHTML = `
  <main class="px-4 py-10 md:py-14">
    <div id="form-root"></div>
    <div id="result-root"></div>
    <div id="toast-root" class="fixed bottom-6 right-6"></div>
  </main>
`;

const formRoot = document.getElementById('form-root');
const resultRoot = document.getElementById('result-root');
const toastRoot = document.getElementById('toast-root');

const formControls = renderInputForm(formRoot, {
  onSubmit: handleSubmit,
  onExample: handleExample,
  onClear: handleClear,
});

renderResults(resultRoot, null);

async function handleSubmit({ title, abstract, includeMethodology, topK }) {
  if (!abstract || abstract.length < config.MIN_ABSTRACT_LENGTH) {
    showToast(`Abstract must be at least ${config.MIN_ABSTRACT_LENGTH} characters.`, 'error');
    return;
  }

  formControls.setLoading(true);
  renderLoading(resultRoot);

  try {
    const payload = await classifyPaper({ title, abstract, includeMethodology, topK });
    renderResults(resultRoot, payload);
    showToast('Classification complete.', 'success');
  } catch (error) {
    renderResults(resultRoot, null);
    showToast(error.message, 'error');
  } finally {
    formControls.setLoading(false);
  }
}

function handleExample({ titleInput, abstractInput }) {
  titleInput.value = SAMPLE_PAPER.title;
  abstractInput.value = SAMPLE_PAPER.abstract;
  abstractInput.dispatchEvent(new Event('input'));
}

function handleClear() {
  renderResults(resultRoot, null);
}

function showToast(message, type = 'info') {
  const toast = document.createElement('div');
  const baseClasses =
    'mt-3 px-4 py-3 rounded-xl shadow-lg text-sm flex items-center gap-3 backdrop-blur border transition-all';
  const palette = {
    success: 'bg-emerald-500/20 border-emerald-500/40 text-emerald-200',
    error: 'bg-rose-500/20 border-rose-500/40 text-rose-200',
    info: 'bg-slate-800/80 border-slate-700 text-slate-200',
  };
  toast.className = `${baseClasses} ${palette[type] || palette.info}`;
  toast.textContent = message;
  toastRoot.appendChild(toast);
  setTimeout(() => {
    toast.classList.add('opacity-0', 'translate-y-2');
  }, 2500);
  setTimeout(() => {
    toast.remove();
  }, 3000);
}
