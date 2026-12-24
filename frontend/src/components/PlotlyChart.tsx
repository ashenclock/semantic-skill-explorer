import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

export interface PlotlyClickEvent {
  points: Array<{
    customdata?: unknown;
    pointNumber?: number;
    x?: number;
    y?: number;
  }>;
}

interface PlotlyChartProps {
  data: unknown[];
  layout: Record<string, unknown>;
  height?: number;
  onPointClick?: (customData: unknown) => void;
}

export function PlotlyChart({ data, layout, height = 430, onPointClick }: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const clickHandlerRef = useRef(onPointClick);
  clickHandlerRef.current = onPointClick;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const mergedLayout = {
      autosize: true,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#FFFFFF",
      font: { family: "Inter, -apple-system, BlinkMacSystemFont, sans-serif", color: "#0F172A", size: 12 },
      margin: { l: 42, r: 18, t: 20, b: 38 },
      ...layout,
    };

    const config = {
      displaylogo: false,
      responsive: true,
      modeBarButtonsToRemove: ["select2d", "lasso2d", "autoScale2d"],
    };

    void Plotly.react(el, data, mergedLayout, config);

    const anyEl = el as HTMLDivElement & {
      on?: (ev: string, fn: (e: PlotlyClickEvent) => void) => void;
      removeAllListeners?: (ev: string) => void;
    };
    if (anyEl.removeAllListeners) {
      anyEl.removeAllListeners("plotly_click");
    }
    if (anyEl.on) {
      anyEl.on("plotly_click", (evt: PlotlyClickEvent) => {
        const first = evt?.points?.[0];
        if (first && clickHandlerRef.current && first.customdata !== undefined) {
          clickHandlerRef.current(first.customdata);
        }
      });
    }

    const ro = new ResizeObserver(() => {
      if (containerRef.current) {
        Plotly.Plots.resize(containerRef.current);
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
    };
  }, [data, layout]);

  useEffect(() => {
    const el = containerRef.current;
    return () => {
      if (el) Plotly.purge(el);
    };
  }, []);

  return <div ref={containerRef} style={{ width: "100%", height: `${height}px` }} />;
}
