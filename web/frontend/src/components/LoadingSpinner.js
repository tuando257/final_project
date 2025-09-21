export function renderLoading(root) {
  root.innerHTML = `
    <div class="flex items-center justify-center py-16">
      <div class="flex items-center gap-3 text-slate-300">
        <span class="h-3 w-3 rounded-full bg-indigo-400 animate-ping"></span>
        <span class="text-sm tracking-wide uppercase">Classifying abstract…</span>
      </div>
    </div>
  `;
}
