interface SkillBarProps {
  label: string;
  value: number;
  color?: string;
  compact?: boolean;
}

export function SkillBar({ label, value, color = "#4F46E5", compact = false }: SkillBarProps) {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0));
  const pct = Math.round(clamped * 100);
  return (
    <div className={compact ? "space-y-0.5" : "space-y-1"}>
      <div className="flex items-center justify-between text-xs">
        <span className="font-medium text-slate-600">{label}</span>
        <span className="font-semibold tabular-nums text-slate-800">{pct}%</span>
      </div>
      <div className={`${compact ? "h-1.5" : "h-2"} w-full overflow-hidden rounded-full bg-slate-100`}>
        <div
          className="h-full rounded-full transition-all duration-300"
          style={{ width: `${pct}%`, backgroundColor: color }}
        />
      </div>
    </div>
  );
}
