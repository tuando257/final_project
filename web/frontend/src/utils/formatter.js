export function formatConfidence(value) {
  return `${Math.round(value * 100)}%`;
}

export function confidenceLevel(value) {
  if (value >= 0.8) return 'high';
  if (value >= 0.5) return 'medium';
  return 'low';
}

export function levelClasses(level) {
  switch (level) {
    case 'high':
      return 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40';
    case 'medium':
      return 'bg-amber-500/20 text-amber-300 border border-amber-500/40';
    default:
      return 'bg-rose-500/20 text-rose-300 border border-rose-500/40';
  }
}
