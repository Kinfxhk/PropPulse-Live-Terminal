import React from "react";
import { AlertTriangle, RotateCcw } from "lucide-react";
import { bi, readStoredLang } from "../i18n";

interface Props {
  children: React.ReactNode;
  label?: string;
  compact?: boolean;
}

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<Props, State> {
  constructor(props: Props) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(err: Error): State {
    return { hasError: true, message: err?.message || bi(readStoredLang(), "未知介面錯誤", "Unknown UI error") };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    // Keep console error for local diagnostics without taking down sibling tiles
    console.error("[PropPulse ErrorBoundary]", this.props.label || "root", error, info.componentStack);
  }

  render() {
    if (!this.state.hasError) return this.props.children;
    const lang = readStoredLang();
    if (this.props.compact) {
      return (
        <div
          className="col-span-12 flex min-h-[160px] flex-col items-center justify-center gap-2 rounded-md border p-3 text-center sm:col-span-6 lg:col-span-4"
          style={{ background: "var(--paper)", borderColor: "var(--down)", color: "var(--ink)" }}
        >
          <AlertTriangle className="h-4 w-4" style={{ color: "var(--down)" }} />
          <div className="text-xs font-semibold">
            {this.props.label
              ? `${this.props.label} ${bi(lang, "顯示異常", "render error")}`
              : bi(lang, "單格顯示異常（其餘頻道不受影響）", "Tile render error (other streams unaffected)")}
          </div>
          <div className="max-w-full truncate text-[10.5px]" style={{ color: "var(--muted)" }}>
            {this.state.message}
          </div>
          <button
            type="button"
            onClick={() => this.setState({ hasError: false, message: "" })}
            className="pp-btn"
          >
            <RotateCcw className="h-3 w-3" />
            {bi(lang, "重新載入此格", "Reload Tile")}
          </button>
        </div>
      );
    }

    return (
      <div
        className="flex h-screen flex-col items-center justify-center gap-3 p-6 text-center"
        style={{ background: "var(--bg)", color: "var(--ink)" }}
      >
        <AlertTriangle className="h-6 w-6" style={{ color: "var(--down)" }} />
        <h1 className="text-sm font-semibold">
          {this.props.label || "PropPulse"} {bi(lang, "發生渲染異常", "render error")}
        </h1>
        <p className="max-w-md text-xs" style={{ color: "var(--muted)" }}>
          {this.state.message}
        </p>
        <button
          type="button"
          onClick={() => this.setState({ hasError: false, message: "" })}
          className="pp-btn pp-btn-solid"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          {bi(lang, "重新嘗試", "Retry")}
        </button>
      </div>
    );
  }
}
