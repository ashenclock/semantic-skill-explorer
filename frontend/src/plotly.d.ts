declare module "plotly.js-dist-min" {
  const Plotly: {
    react: (root: HTMLElement, data: unknown[], layout?: Record<string, unknown>, config?: Record<string, unknown>) => Promise<HTMLElement>;
    purge: (root: HTMLElement) => void;
    Plots: { resize: (root: HTMLElement) => void };
  };
  export default Plotly;
}
