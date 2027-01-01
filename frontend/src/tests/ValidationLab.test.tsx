import { render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { ConformalPanel, ValidationLab } from "../components/ValidationLab";
import { CONFORMAL } from "../data/phase73Snapshot";

vi.mock("echarts-for-react", () => ({ default: () => null }));

const method = "split_conformal_marginal";

describe("Phase 7.3 coverage reporting", () => {
  it("separates the single fitted threshold, test rows and Monte Carlo diagnostic", () => {
    const { container } = render(<ValidationLab />);
    const panel = screen.getByRole("article", { name: "Split-conformal coverage" });
    expect(container).not.toHaveTextContent(/Mondrian|MC sigma|calibrated against 888/i);
    expect(panel).toHaveTextContent(/one threshold.*461 calibration rows/i);
    expect(panel).toHaveTextContent(/0.9067\s*Pooled coverage/);
    expect(panel).toHaveTextContent(/0.90\s*Pooled target/);
    expect(panel).toHaveTextContent(/4.4 ms\s*Half-width/);
    expect(panel).toHaveTextContent(/461\s*Test rows/);
    expect(panel).toHaveTextContent(/Monte Carlo propagation.*0.9805/i);
    expect(panel).toHaveTextContent(/not.*pilot variability/i);
    expect(panel).toHaveTextContent(/no tier-specific calibration/i);

    const table = within(panel).getByRole("table", { name: /observed coverage by simulated FiO₂/i });
    const rows = within(table).getAllByRole("row").slice(1);
    expect(rows.map(row => within(row).getAllByRole("cell").map(c => c.textContent))).toEqual([
      ["431", "0.9026"], ["28", "0.9643"], ["2", "1.0000"],
    ]);
    expect(rows[0]).toHaveTextContent("≥ 0.20");
    expect(rows[1]).toHaveTextContent("0.16 ≤ FiO₂ < 0.20");
    expect(rows[2]).toHaveTextContent("< 0.16");
    expect(panel).toHaveTextContent(/n=2.*too few/i);
    expect(table).not.toHaveTextContent(/target|90%/i);
  });

  it("can show high pooled coverage alongside no coverage in both smaller tiers", () => {
    // Synthetic counterexample: 94/100 overall, 0/4 and 0/2 in the lower FiO₂ tiers.
    const summary = {
      ...CONFORMAL, n_cal: 120, n_test: 100, marginal_coverage: 0.94,
      strata: CONFORMAL.strata.map((tier, i) => ({
        ...tier, n: [94, 4, 2][i], coverage: i === 0 ? 1 : 0,
      })).reverse(),
    };
    render(<ConformalPanel method={method} summary={summary} />);
    const panel = screen.getByRole("article");
    expect(panel).toHaveTextContent("120 calibration rows");
    expect(panel).toHaveTextContent(/100\s*Test rows/);
    expect(panel).toHaveTextContent("0.9400");
    expect(screen.getByRole("row", { name: /0.16 ≤ FiO₂ < 0.20/ })).toHaveTextContent(/4\s*0.0000/);
    expect(screen.getByRole("row", { name: /FiO₂ < 0.16/ })).toHaveTextContent(/2\s*0.0000/);
  });

  it.each([
    ["unknown method", "unverified", CONFORMAL],
    ["no method", undefined, CONFORMAL],
    ["missing stratum", method, { ...CONFORMAL, strata: CONFORMAL.strata.slice(1) }],
    ["duplicate tier", method, { ...CONFORMAL, strata: CONFORMAL.strata.map(t => ({ ...t, name: "normo" })) }],
    ["inconsistent n", method, { ...CONFORMAL, n_test: 460 }],
    ["empty calibration", method, { ...CONFORMAL, n_cal: 0 }],
    ["missing threshold", method, { ...CONFORMAL, q_hat_s: NaN }],
    ["out-of-range coverage", method, { ...CONFORMAL, marginal_coverage: 1.01 }],
  ] as const)("withholds unverified coverage for %s", (_, kind, summary) => {
    render(<ConformalPanel method={kind} summary={summary} />);
    expect(screen.getByRole("status")).toHaveTextContent(/coverage unavailable/i);
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
    expect(screen.getByRole("article")).not.toHaveTextContent(/0.9067|pooled target|Mondrian/i);
  });
});
